import numpy as np
import pytest
import torch

from saferl.algorithms.off_policy.robust_shield import PriorMatchedRobustShield
from saferl.algorithms.off_policy.sac import categorical_values
from saferl.algorithms.proposed.ecs_rl.compositional_inference import (
    InteractionConstraint,
    risk_bounds,
)
from saferl.components.drc_reference import ContaminationMDP, solve_mixed
from saferl.components.trust_region import cpo_direction
from saferl.config import make_config
from saferl.engine.trainer import evaluate_checkpoint, run


@pytest.mark.parametrize(
    "method", ["cpo", "focops_categorical", "sac_lag_categorical", "robust_shield"]
)
def test_counted_checkpoint_smoke(tmp_path, method):
    kwargs = (
        {"warmup": 0, "batch_size": 4}
        if method in {"sac_lag_categorical", "robust_shield"}
        else {"rollout": 8, "minibatch": 8, "epochs": 1}
    )
    environment = {
        "name": "compositional_gridworld",
        "plugin": "saferl.environments.compositional_gridworld:CompositionalGridWorld",
    }
    cfg = make_config(
        values={
            "environment": environment,
            "algorithms": [{"name": method, "kwargs": kwargs}],
            "network": {"hidden": [8, 8]},
            "training": {"steps": 24, "seeds": [0], "device": "cpu"},
            "evaluation": {"interval": 12, "seeds": [10000]},
            "logging": {"results": str(tmp_path)},
        }
    )
    directory = run(cfg, 0, 0)
    import json

    summary = json.loads((directory / "summary.json").read_text())
    assert summary["counters"]["real_interactions"] == 24
    assert summary["counters"]["gradient_updates"] > 0
    metrics = evaluate_checkpoint(directory / summary["checkpoint"], "cpu")["nominal"]
    assert metrics["mean_return"] == summary["evaluation"]["nominal"]["mean_return"]


def test_categorical_expectation():
    reward, cost = categorical_values(
        torch.zeros((1, 2)), torch.tensor([[1.0, 3.0]]), torch.tensor([[0.0, 2.0]]), 0.5
    )
    assert reward.item() == pytest.approx(2 + 0.5 * np.log(2))
    assert cost.item() == 1


def test_cpo_feasible_boundary_and_infeasible_recovery():
    reward = torch.tensor([1.0, 1.0])
    cost = torch.tensor([1.0, 0.0])
    feasible = cpo_direction(reward, cost, reward, cost, 0.25, 0.5)
    assert feasible[0].item() == pytest.approx(-0.25)
    assert feasible.square().sum().item() == pytest.approx(1)
    recovery = cpo_direction(reward, cost, reward, cost, 2, 0.5)
    assert torch.equal(recovery, torch.tensor([-1.0, 0.0]))


def test_joint_shield_matches_ecs_constraints():
    pytest.importorskip("scipy")
    intervals = {i: (0.1, 0.1) for i in range(3)}
    structure = [InteractionConstraint(3, 0, 0.2, "test")]
    shield = PriorMatchedRobustShield()
    result = shield.solve_bounds(intervals, [3], structure, (), hazard_count=2)
    expected = risk_bounds(intervals, [3], structure, hazard_count=2)
    assert np.allclose([result.lower, result.upper], [expected.lower, expected.upper])
    conflict = shield.solve_bounds(intervals, [3], structure, [(3, (0.8, 1))], hazard_count=2)
    assert conflict.status == "model_conflict"


def test_drc_reference_mixes_and_validates_constraint():
    pytest.importorskip("scipy")
    kernel = np.array([[[1, 0], [1, 0]], [[0, 1], [0, 1]]], dtype=float)
    reward = np.array([[2, 0], [0, 0]], dtype=float)
    safety = np.array([[0, 2], [0, 0]], dtype=float)
    initial = np.array([1.0, 0.0])
    robust = ContaminationMDP(kernel, reward, safety, initial, 1, 0.5, 0.5)
    nominal = ContaminationMDP(kernel, reward, safety, initial, 1, 0.5, 0)
    assert robust.evaluate([0, 0])[0] == pytest.approx(8 / 3)
    assert nominal.evaluate([0, 0])[0] == pytest.approx(4)
    assert robust.occupancy_optimum(4 / 3) == pytest.approx(4 / 3)
    result = solve_mixed(robust, 4 / 3, dual_cap=2)
    assert result.converged and result.reward == pytest.approx(4 / 3, abs=0.01)
    with pytest.raises(ValueError, match="infeasible"):
        robust.occupancy_optimum(4)


def test_tabular_drc_counts_empirical_transitions_and_preserves_mixture():
    pytest.importorskip("scipy")
    from gymnasium import spaces

    from saferl.algorithms.off_policy.drc_tabular import TabularContaminationDRC
    from saferl.core.base_environment import BaseSafetyEnv
    from saferl.core.specifications import EnvironmentSpec
    from saferl.core.types import Step
    from saferl.engine.runtime import Runtime

    class FiniteMDP(BaseSafetyEnv):
        spec = EnvironmentSpec(
            "finite_fixture",
            "1",
            spaces.Discrete(2),
            spaces.Discrete(2),
            "Public reward table",
            "Binary cost",
            "Indices",
            1,
        )

        def get_spec(self):
            return self.spec

        def reset(self, *, seed=None, options=None):
            return 0

        def step(self, action):
            return Step(1, 2.0 if action == 0 else 0.0, float(action == 0), True, False)

    options = {
        "public_reward": [[2, 0], [0, 0]],
        "public_safety_signal": [[0, 2], [0, 0]],
        "public_initial_distribution": [1, 0],
        "fail_state": 1,
        "fallback_action": 1,
        "safety_threshold": 1.0,
        "radius": 0.2,
    }
    env = FiniteMDP()
    runtime = Runtime([env], 0)
    runtime.target = 16
    algorithm = TabularContaminationDRC()
    algorithm.setup(env.spec, options)
    algorithm.train_until(runtime, 16)
    assert runtime.step_count == algorithm.counts.sum() == 16
    assert algorithm.mixture.converged
    restored = TabularContaminationDRC()
    restored.setup(env.spec, options)
    restored.load_state_dict(algorithm.state_dict())
    assert restored.mixture == algorithm.mixture
    first_action, policy_index = restored.act(0, None, True)
    assert restored.act(0, policy_index, True) == (first_action, policy_index)


def test_continuous_cpo_counted_policy_update():
    from saferl.algorithms.on_policy.second_order import CPO
    from saferl.engine.runtime import Runtime
    from saferl.environments.gridworld import GridWorld

    env = GridWorld(continuous=True, horizon=3)
    model = CPO()
    model.setup(env.get_spec(), {"hidden": [8, 8], "rollout": 12, "epochs": 1, "minibatch": 12})
    runtime = Runtime([env], 0)
    runtime.target = 24
    model.train_until(runtime, 24)
    assert runtime.step_count == 24
    assert runtime.counters.gradient_updates > 0
    action, _ = model.act(runtime.observation(), None, True)
    assert env.get_spec().action_space.contains(action)
