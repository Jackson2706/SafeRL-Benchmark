import numpy as np

from bcsi.models import risk_bounds as rb


def test_cp_degenerate_and_contains_mle():
    assert rb.clopper_pearson(0, 0, 0.05) == (0.0, 1.0)
    for k, n in [(0, 10), (3, 10), (10, 10), (50, 200)]:
        lo, hi = rb.clopper_pearson(k, n, 0.05)
        assert lo <= k / n <= hi


def test_cp_monotone_in_level():
    a = rb.clopper_pearson(3, 20, 0.01); b = rb.clopper_pearson(3, 20, 0.2)
    assert a[0] <= b[0] and a[1] >= b[1]


def test_split_delta_sums():
    d = rb.split_delta(0.05, weights=(1, 2, 1))
    assert np.isclose(sum(d.values()), 0.05)


def test_lp_box_simplex_bounds_are_attained_extremes():
    c = np.array([0.9, 0.1, 0.5]); lo = np.zeros(3); hi = np.ones(3)
    assert np.isclose(rb.lp_box_simplex(c, lo, hi, maximize=True), 0.9)
    assert np.isclose(rb.lp_box_simplex(c, lo, hi, maximize=False), 0.1)
