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
