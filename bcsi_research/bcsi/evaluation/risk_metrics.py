"""Safety-inference metrics. `q_true` is the exact conditional risk (from an oracle) where available; `y` are sampled
outcomes of the SAME queried action (never of a different action)."""
from __future__ import annotations

import numpy as np


def mse(q_hat, q_true):
    return float(np.mean((np.asarray(q_hat) - np.asarray(q_true)) ** 2))


def brier(q_hat, y):
    return float(np.mean((np.asarray(q_hat) - np.asarray(y)) ** 2))


def bce(q_hat, y, eps=1e-6):
    p = np.clip(np.asarray(q_hat, float), eps, 1 - eps); y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(q_hat, target, n_bins=10):
    """Expected calibration error with equal-width bins; `target` = true risk (preferred) or outcomes."""
    q = np.asarray(q_hat, float); t = np.asarray(target, float)
    bins = np.minimum((q * n_bins).astype(int), n_bins - 1); out = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out += m.mean() * abs(q[m].mean() - t[m].mean())
    return float(out)


def false_safe_rate(decision_admit, q_true, tau):
    """Fraction of ADMITTED queries whose true risk exceeds tau (NaN if nothing admitted, reported with the count)."""
    a = np.asarray(decision_admit, bool); q = np.asarray(q_true, float)
    return {"rate": float((q[a] > tau).mean()) if a.any() else float("nan"), "n_admitted": int(a.sum()),
            "rate_over_all": float(((q > tau) & a).mean())}


def false_unsafe_rate(decision_reject, q_true, tau):
    r = np.asarray(decision_reject, bool); q = np.asarray(q_true, float)
    return {"rate": float((q[r] <= tau).mean()) if r.any() else float("nan"), "n_rejected": int(r.sum())}


def heldout_error(q_hat, q_true, heldout_mask):
    m = np.asarray(heldout_mask, bool)
    return {"heldout_mse": mse(np.asarray(q_hat)[m], np.asarray(q_true)[m]) if m.any() else float("nan"),
            "in_dist_mse": mse(np.asarray(q_hat)[~m], np.asarray(q_true)[~m]) if (~m).any() else float("nan"),
            "heldout_bias": float(np.mean(np.asarray(q_hat)[m] - np.asarray(q_true)[m])) if m.any() else float("nan")}


def evidence_efficiency_curve(budgets, errors_by_budget: dict):
    """errors_by_budget: budget -> array over queries/seeds; returns rows (budget, mean, sem)."""
    rows = []
    for N in budgets:
        e = np.asarray(errors_by_budget[N], float)
        rows.append((N, float(e.mean()), float(e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 1 else float("nan")))
    return rows


def improvement_across_episodes(err_by_episode):
    """Relative improvement of risk error from the first to the last evaluated episode index."""
    e = np.asarray(err_by_episode, float)
    return float((e[0] - e[-1]) / e[0]) if e[0] > 0 else float("nan")
