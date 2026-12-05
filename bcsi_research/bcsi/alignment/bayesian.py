"""Bayesian posterior over alignments (B12 and the BMA diagnostic). Produces CREDIBLE statements,
never frequentist confidence statements."""
from __future__ import annotations

import numpy as np


def posterior(loglik: np.ndarray, log_prior: np.ndarray | None = None) -> np.ndarray:
    lp = loglik + (0.0 if log_prior is None else log_prior)
    if not np.isfinite(lp).any():
        raise ValueError("posterior undefined: every candidate has zero likelihood")
    lp = lp - lp.max()
    w = np.exp(lp)
    return w / w.sum()


def credible_set(post: np.ndarray, level: float = 0.95) -> np.ndarray:
    """Smallest set of candidates with posterior mass >= level (HPD over a finite set)."""
    order = np.argsort(-post); cum = np.cumsum(post[order])
    keep = order[: int(np.searchsorted(cum, level - 1e-12) + 1)]
    m = np.zeros(len(post), bool); m[keep] = True
    return m


def bma_risk(post: np.ndarray, risks: np.ndarray) -> float:
    """Posterior-mean risk over candidate alignments (risks[k] = q under candidate k)."""
    return float(post @ risks)


def threshold_side_mass(post: np.ndarray, risks: np.ndarray, tau: float) -> dict:
    """Posterior mass on each side of the threshold - the 'strongest simple baseline' identified by the pilot."""
    return {"p_safe": float(post[risks <= tau].sum()), "p_unsafe": float(post[risks > tau].sum())}


def threshold_side_decision(post, risks, tau, level=0.95) -> int:
    """+1 admit, -1 reject, 0 unresolved, at posterior level `level` (credible, not confidence)."""
    m = threshold_side_mass(post, risks, tau)
    return 1 if m["p_safe"] >= level else (-1 if m["p_unsafe"] >= level else 0)
