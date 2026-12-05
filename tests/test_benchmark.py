import json

import pytest
import torch

from saferl.components.optimization import gae
from saferl.config import make_config
from saferl.engine.evaluator import upper_cvar
from saferl.engine.runtime import Runtime
from saferl.engine.trainer import evaluate_checkpoint, run
from saferl.environments.gridworld import GridWorld
from saferl.environments.safe_darkroom import QBarrierDarkRoom


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    ("name", "continuous"),
    [
        ("ppo", True),
        ("ppo_lag", False),
        ("recurrent_ppo", False),
        ("recurrent_ppo_lag", True),
        ("ppo_pid_lag", False),
        ("dqn", False),
        ("sac", True),
        ("sac_lag", True),
        ("td3_lag", True),
        ("cpo", False),
        ("pcpo", True),
        ("focops", True),
        ("p3o", False),
    ],
)
def test_cpu_training_and_checkpoint(tmp_path, name, continuous):
    off_policy = {"dqn", "sac", "sac_lag", "td3_lag"}
    options = (
        {"warmup": 0, "batch_size": 2}
        if name in off_policy
        else {
            "rollout": 4,
            "epochs": 1,
            "minibatch": 4,
        }
    )
    cfg = make_config(
        values={
            "environment": {"kwargs": {"continuous": continuous, "horizon": 3}},
            "algorithms": [{"name": name, "kwargs": options}],
            "network": {"hidden": [8, 8]},
            "training": {"steps": 9, "seeds": [0], "device": "cpu"},
            "evaluation": {"interval": 4, "seeds": [10000]},
            "logging": {"results": str(tmp_path)},
        }
    )
    directory = run(cfg, 0, 0)
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["counters"]["real_interactions"] == 9
    assert summary["counters"]["evaluation_interactions"] == 9
    assert summary["counters"]["gradient_updates"] > 0
    restored = evaluate_checkpoint(directory / summary["checkpoint"], device="cpu")
    assert restored["nominal"]["mean_cost"] == summary["evaluation"]["nominal"]["mean_cost"]


def test_runtime_enforces_budget_and_routes_evidence():
    runtime = Runtime([GridWorld(horizon=1)], 0)
    runtime.target = 1
    result = runtime.collect(0)
    assert result.truncated
    assert not result.training.values
    assert not hasattr(result, "evaluation")
    with pytest.raises(RuntimeError, match="budget"):
        runtime.collect(0)


def test_gae_bootstraps_at_time_limit():
    signal = torch.tensor([1.0, 2.0])
    zero = torch.zeros_like(signal)
    advantage, _ = gae(
        signal,
        zero,
        torch.ones_like(signal),
        torch.tensor([False, True]),
        torch.tensor([True, False]),
        0.5,
        0.95,
    )
    torch.testing.assert_close(advantage, torch.tensor([1.5, 2.0]))


def test_cvar_fractional_tail():
    assert upper_cvar([1, 3, 5, 9], 0.375) == pytest.approx((9 + 0.5 * 5) / 1.5)


def test_darkroom_requires_external_source(tmp_path):
    with pytest.raises(ValueError, match="environment.kwargs.source"):
        QBarrierDarkRoom([0, 0])
    with pytest.raises(FileNotFoundError, match="source is missing"):
        QBarrierDarkRoom([0, 0], source=tmp_path / "darkroom.py")


def test_auto_records_actual_device_and_resume_pins_it(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = make_config(
        values={
            "training": {"steps": 2, "seeds": [0]},
            "evaluation": {"interval": 2, "seeds": [10000]},
            "environment": {"kwargs": {"horizon": 2}},
            "algorithms": [{"name": "ppo", "kwargs": {"epochs": 1}}],
            "logging": {"results": str(tmp_path)},
        }
    )
    directory = run(cfg, 0, 0)
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["hardware"]["requested_device"] == "auto"
    assert metadata["hardware"]["device"] == "cpu"
    assert metadata["protocol"]["training"]["device"] == "cpu"

    def unexpected_probe():
        pytest.fail("Resume queried CUDA again after the checkpoint selected CPU")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_probe)
    assert run(cfg, 0, 0, resume=directory / "checkpoints/latest.pt") == directory
