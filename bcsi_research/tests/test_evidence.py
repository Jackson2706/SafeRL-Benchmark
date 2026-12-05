import numpy as np

from bcsi.evidence.episode import EpisodeLogger
from bcsi.evidence.extraction import extract, extract_interaction
from bcsi.records import Observation, StepRecord


def _ep(costs, term_at=None, outer=3):
    lg = EpisodeLogger(task_id=1, outer_episode_id=outer, split="train"); lg.start(0)
    for t, c in enumerate(costs):
        o = Observation(t=t, episode_id=0, task_id=1, standard=np.zeros(2), ego=np.zeros(2))
        lg.log_step(StepRecord(o, 1, 0.0, c, term_at == t, False))
    return lg.end()


def test_interaction_window_and_censoring():
    recs = extract_interaction(_ep([0, 0, 1, 0]), horizon=2, feature_fn=lambda s: s.obs.standard)
    assert [r.outcome for r in recs] == [0, 1, 1, 0]
    assert recs[-1].censored and not recs[1].censored


def test_violation_before_censoring_counts():
    recs = extract_interaction(_ep([0, 0, 0, 1]), horizon=3, feature_fn=lambda s: s.obs.standard)
    assert recs[2].outcome == 1 and not recs[2].censored


def test_outer_episode_propagates_to_provenance():
    ev = extract(_ep([0, 0]), enabled=("D_I",))
    assert all(r.prov.outer_episode_id == 3 for r in ev["D_I"])


def test_retrospective_pair_available_only_after_release():
    from bcsi.evidence.extraction import extract_perception
    from bcsi.records import Provenance, SecondaryReading
    ep = _ep([0, 0, 0])
    ep.retrospective.append(SecondaryReading(1, None, Provenance("secondary", 0, 1, "train", 1, 3)))
    pairs = [r for r in extract_perception(ep) if r.secondary_present]
    assert pairs and pairs[0].prov.t_available == 3
