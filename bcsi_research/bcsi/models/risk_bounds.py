"""Finite-sample interval components and the exact joint (belief x alignment x consequence) solver.

All functions here are pure numpy (no scipy). Calibration labels propagate to RiskEstimate.calibration.
"""
from __future__ import annotations

from functools import lru_cache
from math import exp, lgamma, log

import numpy as np


@lru_cache(maxsize=None)
def clopper_pearson(k: int, n: int, level: float):
    """Exact two-sided Clopper-Pearson interval at miscoverage `level` (by bisection). n = 0 -> [0, 1]."""
    if n == 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    lp = [lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) for j in range(n + 1)]

    def cdf(p, upto):
        if p <= 0:
            return 1.0
        if p >= 1:
            return 1.0 if upto >= n else 0.0
        return sum(exp(lp[j] + j * log(p) + (n - j) * log(1 - p)) for j in range(upto + 1))

    def solve(f, target):
        a, b = 0.0, 1.0
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if f(m) > target else (a, m)
        return (a + b) / 2

    lo = 0.0 if k == 0 else solve(lambda p: cdf(p, k - 1), 1 - level / 2)
    hi = 1.0 if k == n else solve(lambda p: cdf(p, k), level / 2)
    return lo, hi


def cp_vec(k, n, level):
    k = np.ravel(np.asarray(k, int)); n = np.ravel(np.asarray(n, int))
    out = np.array([clopper_pearson(int(a), int(b), float(level)) for a, b in zip(k, n)]).reshape(-1, 2)
    return out[:, 0], out[:, 1]


def belief_box_from_counts(counts, delta_P: float):
    """Exact simultaneous box for a categorical belief from multinomial prototype counts (Bonferroni over cells)."""
    counts = np.asarray(counts, int); n = int(counts.sum()); M = len(counts)
    lo, hi = cp_vec(counts, np.full(M, n), delta_P / M)
    return lo, hi


def consequence_box(k, n, supported, delta_I: float, structural_lo=None, structural_hi=None):
    """Exact CP intervals for supported cells; [0, 1] otherwise, optionally narrowed by DECLARED structural
    constraints. Bonferroni is over ALL prespecified cells of the query (len(k)), never over the data-selected
    supported subset: support depends on outcomes under censoring, and dividing by #supported can break
    simultaneous coverage (C3 blocker 1)."""
    k = np.asarray(k, int); n = np.asarray(n, int); supported = np.asarray(supported, bool)
    lo, hi = cp_vec(k, n, delta_I / max(len(k), 1))
    lo = np.where(supported, lo, 0.0); hi = np.where(supported, hi, 1.0)
    if structural_lo is not None:
        lo = np.maximum(lo, structural_lo)
    if structural_hi is not None:
        hi = np.minimum(hi, structural_hi)
    if (lo > hi + 1e-12).any():
        raise ValueError("structural constraints contradict the data-supported interval")
    return lo, hi


def lp_box_simplex(c, lo, hi, maximize: bool = False) -> float:
    """Exact optimum of c.b over {lo <= b <= hi, sum b = 1} (fractional knapsack / sorted greedy fill)."""
    c = np.asarray(c, float); lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    if (lo > hi + 1e-12).any():
        raise ValueError("inverted belief box (lo > hi)")
    if lo.sum() > 1 + 1e-9 or hi.sum() < 1 - 1e-9:
        raise ValueError("belief box does not intersect the simplex")
    order = np.argsort(-c if maximize else c, kind="stable")
    b = lo.copy(); rem = 1.0 - lo.sum()
    for i in order:
        add = min(hi[i] - lo[i], max(rem, 0.0)); b[i] += add; rem -= add
    return float(c @ b)


def joint_interval(b_lo, b_hi, candidates, admissible, r_lo, r_hi):
    """[q_L, q_U] = min / max of b^T C r over b in box∩simplex, C in admissible candidates, r in [r_lo, r_hi].

    r enters with nonnegative weights, so its extreme is at r_lo (min) / r_hi (max) for every (b, C);
    unsupported anchored cells ([0, 1]) therefore enter INSIDE the optimisation through the candidate map,
    and the unsupported mass varies with (b, C) exactly. Exact for finite candidate sets."""
    idx = np.flatnonzero(admissible)
    if len(idx) == 0:
        raise ValueError("empty admissible set: the model is rejected by the data (check A-B1..A-B3)")
    r_lo = np.asarray(r_lo, float); r_hi = np.asarray(r_hi, float)
    L = min(lp_box_simplex(r_lo[candidates[k]], b_lo, b_hi) for k in idx)
    U = max(lp_box_simplex(r_hi[candidates[k]], b_lo, b_hi, maximize=True) for k in idx)
    return L, U


def joint_interval_edges(b_lo, b_hi, edges, r_lo, r_hi):
    """Conservative OUTER interval for large classes: each local cell i may take any anchored cell k with
    edges[i, k] = True (superset of every admissible permutation). Never narrower than joint_interval."""
    r_lo = np.asarray(r_lo, float); r_hi = np.asarray(r_hi, float)
    if not edges.any(1).all():
        raise ValueError("a local prototype has no admissible anchored edge")
    clo = np.array([r_lo[e].min() for e in edges]); chi = np.array([r_hi[e].max() for e in edges])
    return lp_box_simplex(clo, b_lo, b_hi), lp_box_simplex(chi, b_lo, b_hi, maximize=True)


def unsupported_mass_range(b_lo, b_hi, candidates, admissible, supported):
    """Diagnostic: min / max belief mass falling on unsupported anchored cells over the joint set."""
    s = (~np.asarray(supported, bool)).astype(float)
    return joint_interval(b_lo, b_hi, candidates, admissible, s, s)


def split_delta(delta: float, components=("belief", "alignment", "consequence"), weights=None) -> dict:
    w = np.ones(len(components)) if weights is None else np.asarray(weights, float)
    if not 0 < delta < 1 or len(w) != len(components) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("split_delta: need 0 < delta < 1 and non-negative weights (one per component, positive sum)")
    w = w / w.sum()
    return {c: float(delta * wi) for c, wi in zip(components, w)}
