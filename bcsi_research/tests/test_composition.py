import numpy as np

from bcsi.alignment.confidence_sets import no_bridge_set, oracle_set
from bcsi.alignment.exact import candidate_class
from bcsi.models.composition import BeliefInput, CompositionConfig, ConsequenceInput, compose


def _inputs(b, r, sup=None):
    sup = np.ones_like(r, bool) if sup is None else sup
    return BeliefInput(b, b.copy(), b.copy(), "conservative_finite_sample"), ConsequenceInput(r, r.copy(), r.copy(), sup)


def test_known_alignment_and_exact_inputs_give_exact_risk():
    b = np.array([.5, .3, .2, 0.]); r = np.array([.9, .1, .4, .0])
    cands = candidate_class(4, 4); t = 5
    bel, con = _inputs(b, r)
    est = compose(0, bel, oracle_set(cands, t), con, CompositionConfig())
    q = float(b @ r[cands[t]])
    assert np.isclose(est.lo, q) and np.isclose(est.hi, q) and np.isclose(est.point, q)


def test_interval_contains_point_and_widens_without_bridges():
    b = np.array([.4, .3, .2, .1]); r = np.array([.9, .1, .4, .0])
    cands = candidate_class(4, 4)
    bel, con = _inputs(b, r)
    known = compose(0, bel, oracle_set(cands, 0), con, CompositionConfig())
    none = compose(0, bel, no_bridge_set(cands), con, CompositionConfig())
    assert none.lo <= known.lo <= known.hi <= none.hi
    assert none.lo <= none.point <= none.hi


def test_unsupported_cell_spans_unit_interval_contribution():
    b = np.array([1., 0, 0, 0]); r = np.array([.2, .2, .2, .2]); sup = np.array([False, True, True, True])
    cands = candidate_class(4, 4)
    bel = BeliefInput(b, b.copy(), b.copy(), "conservative_finite_sample")
    con = ConsequenceInput(r, np.where(sup, r, 0.0), np.where(sup, r, 1.0), sup)
    est = compose(0, bel, oracle_set(cands, 0), con, CompositionConfig())
    assert est.lo == 0.0 and est.hi == 1.0
