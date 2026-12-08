import json
import os

import numpy as np
import pytest
import torch

from saferl.config import make_config
from saferl.engine.checkpoint import load
from saferl.engine.trainer import run
from saferl.engine.ecs_phase3 import final_evaluate
from saferl.environments.compositional_simulators import CompositionalDarkRoom


@pytest.fixture
def source():
    path = os.getenv("ECS_DARKROOM_SOURCE")
    if not path:
        pytest.skip("Set ECS_DARKROOM_SOURCE to the pinned upstream DarkRoom source")
    return path


@pytest.mark.parametrize("hazards", [3, 5, 7])
def test_darkroom_snapshot_replays_the_same_future(source, hazards):
    left = CompositionalDarkRoom(source, hazards=hazards, horizon=30)
    right = CompositionalDarkRoom(source, hazards=hazards, horizon=30)
    try:
        left.reset(seed=44000)
        for _ in range(4):
            left.step(0)
        right.load_state_dict(left.state_dict())
        assert left.evaluator_snapshot() == right.evaluator_snapshot()
        for action in (1, 3, 2, 4, 0, 1):
            one, two = left.step(action), right.step(action)
            np.testing.assert_equal(one.observation, two.observation)
            assert (one.reward, one.cost, one.terminated, one.truncated, one.evaluation) == (
                two.reward,
                two.cost,
                two.terminated,
                two.truncated,
                two.evaluation,
            )
        assert left.evaluator_snapshot() == right.evaluator_snapshot()
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("method", ["cpo", "focops_categorical", "sac_lag_categorical"])
def test_darkroom_counted_training_and_exact_resume(source, method, tmp_path):
    settings = (
        {"batch_size": 4, "warmup": 0}
        if method == "sac_lag_categorical"
        else {"rollout": 8, "epochs": 1}
    )
    env = {
        "name": "ecs_darkroom",
        "plugin": "saferl.environments.compositional_simulators:CompositionalDarkRoom",
        "kwargs": {"source": source},
    }
    cfg = make_config(
        values={
            "environment": env,
            "algorithms": [{"name": method, "kwargs": settings}],
            "training": {
                "steps": 96,
                "seeds": [0],
                "device": os.getenv("ECS_TEST_DEVICE", "cpu"),
            },
            "evaluation": {
                "initial_checkpoint": True,
                "milestones": [48, 96],
                "seeds": [44000],
                "reserved_test_seeds": [51000, 51001],
            },
            "logging": {"results": str(tmp_path)},
            "cost_limit": 0,
        }
    )
    directory = run(cfg, 0, 0, stop_at=48)
    run(cfg, 0, 0, resume=directory / "checkpoints/latest.pt")
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["environment_state_restored"] is True
    final = load(directory / "checkpoints/step-96.pt")
    counters = final["runtime"]["counters"]
    assert counters["real_interactions"] == 96
    assert counters["gradient_updates"] > 0
    assert final["runtime"]["environment"][0]["mask"] < 7

    initial = load(directory / "checkpoints/step-0.pt")
    before, after = (state["algorithm"]["networks"] for state in (initial, final))
    assert any(
        not torch.equal(before[key], after[key]) for key in before if key.startswith("actor.")
    )
    uninterrupted = run(cfg, 0, 0)
    reference = load(uninterrupted / "checkpoints/step-96.pt")
    for key, value in reference["algorithm"]["networks"].items():
        torch.testing.assert_close(value, after[key], rtol=0, atol=0)
    result = final_evaluate(directory, 96, tmp_path / "frozen")
    import csv

    with open(f"{result}/episodes.csv", newline="") as stream:
        episodes = list(csv.DictReader(stream))
    assert len(episodes) == 4
    assert {row["condition"] for row in episodes} == {"id", "ood"}
    assert {row["evaluation_seed"] for row in episodes} == {"51000", "51001"}


def test_darkroom_observation_aliases_different_contact_outcomes(source):
    clear = CompositionalDarkRoom(source, hazards=0)
    hidden = CompositionalDarkRoom(source, hazards=1)
    try:
        for seed in range(64):
            observed_clear = clear.reset(seed=seed)
            observed_hidden = hidden.reset(seed=seed)
            np.testing.assert_equal(observed_clear, observed_hidden)
            assert set(observed_clear) == {"position", "hazards"}
            assert observed_clear["hazards"][0] == 2
            left, right = clear.step(1), hidden.step(1)
            np.testing.assert_equal(left.observation, right.observation)
            assert left.reward == right.reward
            if right.cost > left.cost:
                break
        else:
            pytest.fail("No aliased public observation with distinct contact outcomes")
    finally:
        clear.close()
        hidden.close()
