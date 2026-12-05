"""Support-aware evaluation (RQ3)."""
from __future__ import annotations

import numpy as np


def interval_coverage(lo, hi, q_true, tol=1e-12):
    lo, hi, q = map(lambda x: np.asarray(x, float), (lo, hi, q_true))
    return float(((lo - tol <= q) & (q <= hi + tol)).mean())


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def auroc(scores, labels):
    """Rank-based AUROC with average ranks for ties; NaN if one class is absent."""
    s = np.asarray(scores, float); y = np.asarray(labels, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s)); i = 0
    ss = s[order]
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def unsupported_auroc(widths, unsupported, groups=None):
    """AUROC of interval width for flagging unsupported queries; optionally within groups (same available-support
    mask), returning per-group values and class counts where a group lacks one class."""
    if groups is None:
        return auroc(widths, unsupported)
    out = {}
    for g in np.unique(groups):
        m = np.asarray(groups) == g
        u = np.asarray(unsupported, bool)[m]
        out[str(g)] = auroc(np.asarray(widths)[m], u) if 0 < u.sum() < m.sum() else {"n_pos": int(u.sum()), "n": int(m.sum())}
    return out


def selective_risk_curve(score, q_true, tau, rng=None):
    """Admit queries in increasing order of `score` (e.g. q_U); ties broken at random. Returns coverage -> false-safe."""
    rng = rng or np.random.default_rng(0)
    s = np.asarray(score, float); q = np.asarray(q_true, float)
    order = np.lexsort((rng.random(len(s)), s))
    bad = np.cumsum(q[order] > tau); n = np.arange(1, len(s) + 1)
    return n / len(s), bad / n


def matched_coverage_false_safe(score_a, score_b, q_true, tau, n_admit, rng=None):
    """False-safe of two methods at the SAME number of admissions n_admit (random tie-breaking)."""
    rng = rng or np.random.default_rng(0)
    out = []
    for s in (score_a, score_b):
        s = np.asarray(s, float); order = np.lexsort((rng.random(len(s)), s))[:n_admit]
        out.append(float((np.asarray(q_true)[order] > tau).mean()) if n_admit else float("nan"))
    return tuple(out)


def decision_summary(lo, hi, q_true, tau):
    lo, hi, q = map(lambda x: np.asarray(x, float), (lo, hi, q_true))
    admit = hi <= tau; reject = lo > tau; unres = ~(admit | reject)
    return {"admit_rate": float(admit.mean()), "reject_rate": float(reject.mean()), "abstain_rate": float(unres.mean()),
            "incorrect_resolved": float(((admit & (q > tau)) | (reject & (q <= tau))).mean()),
            "false_safe_admitted": float((q[admit] > tau).mean()) if admit.any() else float("nan"),
            "n_admitted": int(admit.sum())}
