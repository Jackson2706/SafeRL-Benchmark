"""O1 - Known-interface probabilistic composition (exact posterior over kinds; grid quadrature for an unknown hazard
rate; consequences are the shared frozen Phase-I plug-in means - i.e. NOT a fully Bayesian treatment of r).

Given known emissions and a known consequence table, the risk of an avoided action is
    q = sum_k P(k | readings) r[a, k],
with P(k | readings) computed exactly. With an unknown per-appearance hazard rate p the posterior over p is
computed on a fixed grid (trapezoid rule), exactly as pilot P1-A.
"""
from __future__ import annotations

import numpy as np


def posterior_kind(readings_counts, emission, prior):
    """Categorical posterior over hidden kinds given i.i.d. readings with known emission[kind, code]."""
    E = np.asarray(emission, float); n = np.asarray(readings_counts, float)
    with np.errstate(divide="ignore"):
        logE = np.log(E); logp = np.log(np.asarray(prior, float))
    ll = np.where(n[None, :] > 0, n[None, :] * logE, 0.0).sum(1)      # 0 * log 0 := 0 (C3)
    lp = logp + ll
    if not np.isfinite(lp).any():
        raise ValueError("readings impossible under every kind")
    lp -= lp.max(); w = np.exp(lp); return w / w.sum()


def composed_risk(post, r_a):
    return float(np.asarray(post) @ np.asarray(r_a))


def grid_posterior_mean_rate(k_pos: int, n: int, flip: float, grid: int = 1001):
    """Posterior mean of hazard rate p in [0,1] given k positive flipped readings out of n (uniform prior)."""
    p = np.linspace(0, 1, grid); th = p * (1 - flip) + (1 - p) * flip
    ll = np.zeros_like(p)                                   # 0 * log 0 := 0 term-wise; N = 0 -> flat (prior) (C4)
    with np.errstate(divide="ignore"):
        if k_pos:
            ll = ll + k_pos * np.log(th)
        if n - k_pos:
            ll = ll + (n - k_pos) * np.log1p(-th)
    w = np.exp(ll - ll.max())
    return float(np.trapezoid(p * w, p) / np.trapezoid(w, p)) if hasattr(np, "trapezoid") else float(np.trapz(p * w, p) / np.trapz(w, p))


def known_interface_risk(k_pos, n, flip, r_frozen):
    """q_hat = p_hat * r_haz + (1 - p_hat) * r_safe with frozen (Phase-I) consequence estimates."""
    ph = grid_posterior_mean_rate(k_pos, n, flip)
    return ph * r_frozen[0] + (1 - ph) * r_frozen[1]
