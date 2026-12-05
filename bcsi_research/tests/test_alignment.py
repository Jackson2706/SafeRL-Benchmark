import itertools

import numpy as np

from bcsi.alignment.confidence_sets import lr_set, no_bridge_set
from bcsi.alignment.exact import candidate_class
from bcsi.alignment.likelihood import NoiseModel, bridge_counts, loglik
from bcsi.alignment.synchronization import hungarian
from bcsi.records import BridgeRecord, Provenance


def test_hungarian_matches_brute_force(rng):
    for _ in range(20):
        C = rng.random((5, 5))
        best = min(itertools.permutations(range(5)), key=lambda p: sum(C[i, p[i]] for i in range(5)))
        got = hungarian(C)
        assert np.isclose(sum(C[i, got[i]] for i in range(5)), sum(C[i, best[i]] for i in range(5)))


def test_loglik_zero_times_log_zero():
    P = np.eye(3)
    cands = candidate_class(3, 3)
    ll = loglik(np.diag([5.0, 5.0, 5.0]), NoiseModel.from_matrix(P), cands)
    ident = [i for i, c in enumerate(cands) if (c == np.arange(3)).all()][0]
    assert ll[ident] == 0.0 and np.isneginf(np.delete(ll, ident)).all()


def test_lr_set_covers_truth_with_many_bridges(rng):
    M = 4; P = 0.85 * np.eye(M) + 0.15 / M
    cands = candidate_class(M, M); true = 7; pi = cands[true]
    C = np.zeros((M, M))
    for _ in range(2000):
        i = rng.integers(M); C[i, rng.choice(M, p=P[pi[i]])] += 1
    res = lr_set(C, NoiseModel.from_matrix(P), cands, 0.05)
    assert res.admissible[true] and res.admissible.sum() == 1


def test_no_bridges_everything_admissible():
    res = no_bridge_set(candidate_class(4, 4))
    assert res.admissible.all()


def test_bridge_counts_skip_out_of_range_codes():
    pv = Provenance("bridge", 0, 0, "train", 0, 1)
    recs = [BridgeRecord("P", 4, 1, 1.0, pv), BridgeRecord("P", 1, 1, 1.0, pv)]   # 4 = CLEAR
    C = bridge_counts(recs, 4, 4, "P")
    assert C.sum() == 1 and C[1, 1] == 1
