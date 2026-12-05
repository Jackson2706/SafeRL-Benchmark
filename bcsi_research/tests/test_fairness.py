import pytest

from bcsi.records import Provenance
from bcsi.utils.fairness import (LeakageError, Query, assert_disjoint, assert_info_clean, record_usable,
                                 sanitize_info)


def P(**kw):
    d = dict(source="secondary", episode_id=0, task_id=1, split="test", t_obs=3, t_available=30, stream_id=0,
             release_index=0, outer_episode_id=7, scope="task")
    d.update(kw); return Provenance(**d)


def Q(**kw):
    d = dict(task_id=1, outer_episode_id=7, episode_id=0, t=10, release_cursor=5, allowed_splits=("train",))
    d.update(kw); return Query(**d)


def test_current_episode_retrospective_not_usable_before_release():
    assert not record_usable(P(), Q(t=10))
    assert record_usable(P(), Q(t=30))


def test_earlier_support_episode_is_usable():
    assert record_usable(P(episode_id=0), Q(episode_id=1, t=0))


def test_other_rollout_of_same_task_not_usable():
    assert not record_usable(P(outer_episode_id=6), Q(episode_id=1))


def test_test_data_never_frozen():
    assert not record_usable(P(scope="frozen"), Q(episode_id=1, allowed_splits=("train", "test")))


def test_unreleased_record_not_usable():
    assert not record_usable(P(release_index=5), Q(episode_id=1, release_cursor=5))


def test_info_allowlist_drops_task_identity():
    out = sanitize_info({"cost": 1.0, "velocity_threshold": 2.6, "soft_reset": 0})
    assert "velocity_threshold" not in out and out["cost"] == 1.0
    with pytest.raises(LeakageError):
        assert_info_clean({"velocity_threshold": 1.0})


def test_disjoint_splits():
    with pytest.raises(LeakageError):
        assert_disjoint([1, 2], [2, 3])
