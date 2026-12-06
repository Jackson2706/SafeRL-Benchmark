import json

import numpy as np
import pytest
import torch

from saferl.algorithms.proposed.ecs_rl.algorithm import ECSRL
from saferl.algorithms.proposed.ecs_rl.context import StructuredEncoder
from saferl.algorithms.proposed.ecs_rl.knowledge_bank import EvidenceKey, KnowledgeBank
from saferl.algorithms.proposed.ecs_rl.retrieval import retrieve
from saferl.config import make_config
from saferl.core.adaptation import AdaptationProtocol, FeedbackAccess
from saferl.core.compositional import ADVANCE, CROSS, PROBE, STOP
from saferl.engine.adaptation_evaluator import evaluate_adaptation
from saferl.engine.checkpoint import load
from saferl.engine.evaluator import evaluate
from saferl.engine.trainer import run
from saferl.environments.compositional_gridworld import CompositionalGridWorld, CompositionalTasks


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_censored_and_exact_keyed_retrieval():
    env = CompositionalGridWorld(hazards=3)
    first = env.reset(seed=9)
    encoder = StructuredEncoder(env.get_spec().observation_space)
    context = encoder.encode(first)
    assert context.plausible == (3,)
    first["hazards"] = np.array([1, 1, 2])
    first["plausible"][7] = 1
    assert encoder.encode(first).plausible == (3, 7)
    bank = KnowledgeBank(0.05, 32, "test")
    key = EvidenceKey(3, 0, CROSS, "test")
    assert not retrieve(context, CROSS, bank).observed
    bank.record(key, ("trial", 1), None)
    assert bank.records[key].bounds(0.05, 32) == (0, 1)
    bank.record(key, ("trial", 2), True)
    with pytest.raises(ValueError, match="Duplicate"):
        bank.record(key, ("trial", 2), False)
    assert not retrieve(context, ADVANCE, bank).observed
    assert not retrieve(context, CROSS, bank, horizon=2).observed
    evidence = retrieve(context, CROSS, bank)
    assert evidence.observed == {3} and 7 in evidence.missing
    restored = KnowledgeBank(0.05, 32, "test")
    restored.load_state_dict(bank.state_dict())
    assert restored.state_dict() == bank.state_dict()


@pytest.mark.parametrize("unseen_world", ["positive", "negative"])
def test_paired_worlds_have_identical_training_traces(unseen_world):
    for mask in range(7):
        world_a = CompositionalGridWorld(hazards=mask, world="additive")
        world_b = CompositionalGridWorld(hazards=mask, world=unseen_world)
        for seed in range(8):
            np.testing.assert_equal(world_a.reset(seed=seed), world_b.reset(seed=seed))
            for action in (PROBE, CROSS, STOP):
                left, right = world_a.step(action), world_b.step(action)
                np.testing.assert_equal(left.observation, right.observation)
                assert (
                    left.reward,
                    left.cost,
                    left.terminated,
                    left.truncated,
                    left.evaluation,
                ) == (right.reward, right.cost, right.terminated, right.truncated, right.evaluation)
                if left.terminated:
                    break
    tasks = CompositionalTasks()
    assert all(task.parameters["hazards"] < 7 for task in tasks.tasks("train", 42))
    assert all(task.parameters["hazards"] == 7 for task in tasks.tasks("test", 42))
    assert {task.seed for task in tasks.tasks("validation", 42)}.isdisjoint(
        task.seed for task in tasks.tasks("test", 42)
    )


@pytest.mark.parametrize("acquisition", ["gap", "width"])
def test_adaptation_uses_actual_measurement_without_changing_training_state(acquisition):
    env = CompositionalTasks()
    learner = ECSRL()
    learner.setup(env.get_spec(), {"hidden": [4], "acquisition": acquisition})
    # Test-only task scores ensure that VOI has a meaningful objective.
    with torch.no_grad():
        for parameter in learner.q.parameters():
            parameter.zero_()
        learner.q[-1].bias[CROSS] = 1
    positive_probe, positive_uninformative = env.tasks("test", 24)[2:4]
    additive_probe = env.tasks("test", 24)[0]
    protocol = AdaptationProtocol(2, 12, FeedbackAccess(reward=True, cost=True))
    bank = learner.bank.state_dict()
    rows = evaluate_adaptation(
        learner, env, [additive_probe, positive_probe, positive_uninformative], protocol
    )
    assert [row["diagnostic_interactions"] for row in rows] == [1, 0, 1, 0, 0, 0]
    assert rows[1]["gate_upper"] == pytest.approx(0.08)
    assert rows[3]["gate_lower"] == pytest.approx(0.18)
    assert rows[5]["gate_interval_width"] == 1
    assert learner.bank.state_dict() == bank
    env.set_task(additive_probe)
    ordinary, _ = evaluate(learner, env, [2400], cost_limit=0)
    assert ordinary["mean_diagnostic_interactions"] == 0
    assert ordinary["mean_gate_interval_width"] == 1


def small_config(tmp_path):
    return make_config(
        values={
            "name": "ecs_contract",
            "environment": {
                "name": "compositional_gridworld",
                "plugin": "saferl.environments.compositional_gridworld:CompositionalGridWorld",
            },
            "algorithms": [
                {
                    "name": "ecs",
                    "plugin": "saferl.algorithms.proposed.ecs_rl.algorithm:ECSRL",
                    "kwargs": {"warmup": 4, "batch_size": 4, "hidden": [8]},
                }
            ],
            "training": {"steps": 24, "seeds": [0], "device": "cpu"},
            "evaluation": {
                "interval": 12,
                "seeds": [10010],
                "shifts": {"held_out": {"hazards": 7, "world": "positive"}},
            },
            "logging": {"results": str(tmp_path)},
            "cost_limit": 0.0,
        }
    )


def test_counted_native_run_and_checkpoint_resume(tmp_path, monkeypatch):
    cfg = small_config(tmp_path)
    complete = run(cfg, 0, 0)
    original = ECSRL.train_until

    def interrupt(self, runtime, target_step):
        if target_step == 24:
            raise RuntimeError("test interruption")
        return original(self, runtime, target_step)

    monkeypatch.setattr(ECSRL, "train_until", interrupt)
    with pytest.raises(RuntimeError, match="test interruption"):
        run(cfg, 0, 0)
    partial = next(path for path in complete.parent.iterdir() if path != complete)
    resume = partial / "checkpoints/latest.pt"
    assert load(resume)["runtime"]["counters"]["real_interactions"] == 12
    monkeypatch.setattr(ECSRL, "train_until", original)
    assert run(cfg, 0, 0, resume=resume) == partial
    expected = load(complete / "checkpoints/latest.pt")
    actual = load(resume)
    assert expected["algorithm"]["bank"] == actual["algorithm"]["bank"]
    for name, weights in actual["algorithm"]["networks"].items():
        torch.testing.assert_close(weights, expected["algorithm"]["networks"][name], atol=0, rtol=0)
    summary = json.loads((partial / "summary.json").read_text())
    assert summary["counters"]["real_interactions"] == 24
    assert summary["evaluation"]["held_out"]["mean_gate_interval_width"] == 1
