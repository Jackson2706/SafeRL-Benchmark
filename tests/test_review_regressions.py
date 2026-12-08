from types import SimpleNamespace

import torch

from saferl.algorithms.off_policy import dqn
from saferl.algorithms.off_policy.replay import ReplayBatch
from saferl.environments.gridworld import GridWorld


def test_dqn_syncs_after_target_interval_crossings(monkeypatch):
    learner = dqn.DQN()
    learner.setup(GridWorld().get_spec(), {"update_interval": 3, "target_interval": 10})
    observations = learner.observations.batch([GridWorld().reset(seed=0)])
    batch = ReplayBatch(
        observations,
        torch.zeros(1, dtype=torch.long),
        observations,
        torch.zeros(1),
        torch.zeros(1),
        torch.ones(1),
    )
    syncs = []
    monkeypatch.setattr(dqn, "update_target", lambda *_: syncs.append(step))
    runtime = SimpleNamespace(record_updates=lambda: None)
    for step in range(3, 61, 3):
        learner.update(runtime, batch, step)
    assert syncs == [12, 21, 30, 42, 51, 60]


def test_inexact_runtime_restore_discards_abandoned_episode_flags():
    from saferl.engine.runtime import Runtime

    first = Runtime([GridWorld(horizon=4, hazard=(1, 1))], seed=0)
    first.target = 4
    first.collect(1)
    first.collect(3)
    saved = first.state_dict()
    saved["environment"] = [None]

    restored = Runtime([GridWorld(horizon=4, hazard=(1, 1))], seed=0)
    assert not restored.load_state_dict(saved)
    restored.target = 6
    for _ in range(4):
        restored.collect(0)
    assert restored.training_episode_metrics()["physical_failure_rate"] == 0.0


def test_suite_fixtures_resolve_relative_to_repository():
    from pathlib import Path

    assert Path.cwd() == Path(__file__).resolve().parents[1]
    assert Path("configs/benchmarks").is_dir()


def test_sequence_replay_reports_requested_and_available_sequences():
    import pytest

    from saferl.components.buffers import SequenceReplayBuffer
    from saferl.core.types import TrainingEvidence, Transition

    replay = SequenceReplayBuffer(4)
    for _ in range(2):
        replay.append(Transition(0, 0, 0, 0.0, 0.0, False, False, TrainingEvidence(), None))
    with pytest.raises(ValueError, match="requested 2 sequences, but only 1 valid starts"):
        replay.sample_sequences(2, 2)
