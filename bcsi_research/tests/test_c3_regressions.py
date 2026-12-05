"""Regression tests for Codex C3 findings (written, not executed)."""
import numpy as np

from bcsi.alignment.confidence_sets import outer_birkhoff_edges
from bcsi.alignment.likelihood import NoiseModel
from bcsi.alignment.synchronization import max_assignment
from bcsi.baselines.statistical import safety_equivalence_aggregation
from bcsi.models import risk_bounds as rb
from bcsi.pipeline import FiniteBCSI, FiniteBCSIConfig


def test_impossible_edges_never_beat_finite_assignment():
    V = np.array([[0.0, -np.inf], [-1.38e13, -np.inf]])        # only the identity has no impossible edge... but
    V = np.array([[0.0, -np.inf], [-np.inf, -1.38e13]])        # identity finite (-1.38e13); swap impossible
    assert list(max_assignment(V)) == [0, 1]


def test_outer_edges_keep_true_edges():
    P = np.array([[1.0, 0.0], [1 - 1e-6, 1e-6]])
    E = outer_birkhoff_edges(np.array([[1.0, 0.0], [0.0, 1e12]]), NoiseModel.from_matrix(P), 0.05, 2)
    assert E[0, 0] and E[1, 1]


def test_consequence_delta_not_divided_by_supported_subset():
    k = np.array([1, 0, 0, 0]); n = np.array([1, 0, 0, 0]); sup = n >= 1
    lo, _ = rb.consequence_box(k, n, sup, 0.05)
    lo_all, _ = rb.cp_vec(k, n, 0.05 / 4)
    assert np.isclose(lo[0], lo_all[0])


def test_outer_path_never_narrower_than_exact(rng):
    M = 4; P = 0.8 * np.eye(M) + 0.2 / M; noise = NoiseModel.from_matrix(P)
    bc = rng.multinomial(100, np.full(M, .25)); br = rng.integers(0, 15, size=(M, M)).astype(float)
    cons = {0: (rng.integers(0, 20, size=M), np.full(M, 20))}
    ex, _ = FiniteBCSI(FiniteBCSIConfig(M=M), noise).infer(bc, br, cons)
    ou, _ = FiniteBCSI(FiniteBCSIConfig(M=M, composition="outer_edges"), noise).infer(bc, br, cons)
    assert ou[0].lo <= ex[0].lo + 1e-12 and ou[0].hi >= ex[0].hi - 1e-12


def test_safety_equivalence_keeps_threshold_straddling_range():
    P = np.full((2, 2), 0.5)                                     # identical rows: one observational class
    out = safety_equivalence_aggregation(np.zeros((2, 2)), NoiseModel.from_matrix(P), np.array([1.0, 0.0]),
                                         {0: (np.array([10, 90]), np.array([100, 100]))})[0]
    assert out.hi - out.lo > 0.5
