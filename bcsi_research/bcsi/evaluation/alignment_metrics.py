"""Alignment / identification metrics (RQ1)."""
from __future__ import annotations

import numpy as np


def alignment_accuracy(ml_perm, true_perm):
    return float(np.mean(np.asarray(ml_perm) == np.asarray(true_perm)))


def set_coverage(admissible_masks, true_indices):
    a = np.asarray(admissible_masks, bool); t = np.asarray(true_indices, int)
    return float(a[np.arange(len(t)), t].mean())


def identification_rates(widths, covers, decisions, true_decisions, n_adm, eps=0.05):
    """risk identified = width <= eps AND covers truth; decision identified = resolved AND correct; full = |C_B| == 1."""
    w = np.asarray(widths); c = np.asarray(covers, bool); d = np.asarray(decisions); td = np.asarray(true_decisions)
    return {"full_alignment": float((np.asarray(n_adm) == 1).mean()),
            "risk_identified": float(((w <= eps) & c).mean()),
            "decision_identified": float(((d != 0) & (d == td)).mean()),
            "wrong_resolved_decision": float(((d != 0) & (d != td)).mean())}


def required_budget(budgets, rate_by_budget, level=0.8):
    """Smallest budget whose rate >= level; returns (budget, censored). Censored = never reached on the grid
    (reported as > max budget, never as early)."""
    for N in budgets:
        if rate_by_budget[N] >= level:
            return N, False
    return float("inf"), True


def oracle_width_error(width_hat, width_oracle):
    return float(np.mean(np.asarray(width_hat) - np.asarray(width_oracle)))
