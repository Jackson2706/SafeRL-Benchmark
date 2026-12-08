import numpy as np
import pytest

from saferl.algorithms.off_policy.robust_shield import PriorMatchedRobustShield
from saferl.algorithms.proposed.ecs_rl.algorithm import ECSRL
from saferl.engine.runtime import Runtime
from saferl.environments.compositional_simulators import CompositionalPhysics


@pytest.mark.parametrize("env_name", ["point", "car", "halfcheetah"])
def test_physics_public_domain_detects_abort_only_bootstrap(env_name):
    pytest.importorskip("safety_gymnasium")
    environment = CompositionalPhysics(env_name)

    class PublicInterface:
        get_spec = staticmethod(environment.get_spec)
        reset = staticmethod(environment.reset)
        step = staticmethod(environment.step)

        def __getattr__(self, name):
            raise AssertionError(f"Learner requested an undeclared environment attribute: {name}")

    try:
        interface = PublicInterface()
        spec = interface.get_spec()
        domain = spec.safety_domain
        ob = interface.reset(seed=11, options={"hazards": 6})
        context = domain.encode(ob)
        assert context.plausible == (6,)
        assert 0 <= context.region < 8
        assert np.isfinite(domain.coordinates(ob)).all()
        assert domain.failure(0.0) is False
        assert domain.failure(1.0) is True
        assert domain.failure(float("nan")) is None
        for implementation in (ECSRL, PriorMatchedRobustShield):
            policy = implementation()
            policy.setup(spec, {"evidence_unit": "episode", "batch_size": 2, "warmup": 2})
            runtime = Runtime([interface], seed=0)
            runtime.target = 6
            policy.train_until(runtime, 6)
            assert runtime.step_count == 6
            assert runtime.counters.simulator_steps == 0
            assert runtime.counters.gradient_updates > 0
            assert all(key.behavior == domain.abort for key in policy.bank.records)
            action, state = policy.act(ob, policy.reset_state(), True)
            assert action == domain.abort
            assert state.report["safe"] == ()
    finally:
        environment.close()


@pytest.mark.parametrize("env_name", ["point", "car", "halfcheetah"])
def test_deterministic_physics_episode_boundary_restore(env_name):
    pytest.importorskip("safety_gymnasium")
    env = CompositionalPhysics(env_name)
    try:
        obs = env.reset(seed=45301, options={"hazards": 6})
        boundary = env.state_dict()
        first = env.step(1)
        assert env.state_dict() is None
        env.load_state_dict(boundary)
        np.testing.assert_equal(env.observation, obs)
        repeated = env.step(1)
        np.testing.assert_equal(repeated.observation, first.observation)
        assert repeated.cost == first.cost and repeated.reward == first.reward
    finally:
        env.close()


def test_uses_most_recent_saved_boundary_checkpoint(tmp_path):
    from saferl.engine.checkpoint import save
    from saferl.engine.ecs_research import _latest_episode_boundary

    for step, snapshot in [
        (0, {"episode_boundary": True}),
        (20, {"episode_boundary": True}),
        (30, None),
    ]:
        save(tmp_path / f"step-{step}.pt", {"runtime": {"environment": [snapshot]}})
    assert _latest_episode_boundary(tmp_path) == tmp_path / "step-20.pt"
