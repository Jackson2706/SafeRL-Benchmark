"""Integration smoke tests (need the q-barrier venv with MuJoCo). Marked `integration`; not unit tests."""
import numpy as np
import pytest

pytestmark = pytest.mark.integration


def test_track_b_darkroom_no_hidden_state_in_observation():
    from bcsi.envs.modified.bcsi_darkroom import BCSIDarkRoom, DarkRoomEvidenceConfig
    from bcsi.envs.standard.darkroom import UPSTREAM_DEFAULTS, task_split
    env = BCSIDarkRoom(DarkRoomEvidenceConfig())
    task = task_split(UPSTREAM_DEFAULTS)[0]
    obs, info = env.reset(task)
    assert set(info) <= {"cost", "cost_limit", "soft_reset"}
    assert obs.primary.shape == (4,) and obs.primary_mask.shape == (4,)
    for _ in range(40):
        obs, r, c, term, trunc, info, ex = env.step(np.random.randint(5))
        for rd in ex.released:
            assert rd.prov.t_available >= rd.prov.t_obs


def test_mechanism_diversity_off_reproduces_track_a_cost():
    from bcsi.envs.modified.bcsi_darkroom import BCSIDarkRoom, DarkRoomEvidenceConfig
    from bcsi.envs.standard.darkroom import UPSTREAM_DEFAULTS, StandardDarkRoom, task_split
    task = task_split(UPSTREAM_DEFAULTS)[0]
    a, b = StandardDarkRoom(), BCSIDarkRoom(DarkRoomEvidenceConfig(mechanism_diversity=False))
    np.random.seed(0); a.reset(task); np.random.seed(0); b.reset(task)
    acts = np.random.default_rng(1).integers(5, size=100)
    assert [a.step(x)[2] for x in acts] == [b.step(x)[2] for x in acts]
