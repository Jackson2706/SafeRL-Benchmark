"""Admissible alignment sets.

lr_set: C_B = {c : l_max - l(c) <= log(K / delta)}.
  Valid at level delta under A-B1 (known noise model), A-B2 (conditionally independent / sequentially
  factorising records), A-B3 (truth in the class), A-B4 (bridge codes are the belief's codes).
  Proof sketch: for each fixed c, E_{c0}[L(c)/L(c0)] <= 1; by Ville's inequality on the likelihood-ratio
  supermartingale P(sup_n L_n(c)/L_n(c0) >= K/delta) <= delta/K; union over K candidates -> <= delta.
  Hence the guarantee is anytime-valid (bridges may arrive adaptively).

If the noise model is not `known`, the returned AlignmentResult is labelled `approximate`.
"""
from __future__ import annotations

import numpy as np

from bcsi.alignment.bayesian import posterior as _posterior
from bcsi.alignment.likelihood import NoiseModel, loglik
from bcsi.records import AlignmentResult


def lr_set(counts, noise: NoiseModel, candidates: np.ndarray, delta: float, log_prior=None) -> AlignmentResult:
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if not np.isfinite(loglik(counts, noise, candidates)).any():
        raise ValueError("every candidate has zero likelihood: the bridge noise model is rejected by the data")
    l = loglik(counts, noise, candidates)
    K = len(candidates)
    thr = np.log(K / delta)
    adm = (l.max() - l) <= thr
    return AlignmentResult(candidates=candidates, loglik=l, admissible=adm, ml_index=int(np.argmax(l)),
                           posterior=_posterior(l, log_prior), calibration=noise.calibration, delta=delta)


def lr_set_multi(counts_list, noises, candidates_list, delta: float):
    """Several sources aligned to the anchor; Bonferroni split delta / S across sources."""
    if not len(counts_list) == len(noises) == len(candidates_list):
        raise ValueError("lr_set_multi: counts, noises and candidate lists must have equal length")
    S = len(counts_list)
    return [lr_set(c, n, cand, delta / S) for c, n, cand in zip(counts_list, noises, candidates_list)]


def no_bridge_set(candidates: np.ndarray) -> AlignmentResult:
    """Missing bridge evidence: every candidate is admissible (exact, trivially)."""
    K = len(candidates)
    return AlignmentResult(candidates, np.zeros(K), np.ones(K, bool), 0, np.full(K, 1 / K), "exact_lr_set", 0.0)


def oracle_set(candidates: np.ndarray, true_index: int) -> AlignmentResult:
    """Diagnostic only (oracle alignment ablation). Never used by deployable configurations."""
    K = len(candidates); adm = np.zeros(K, bool); adm[true_index] = True
    post = adm.astype(float)
    return AlignmentResult(candidates, np.zeros(K), adm, true_index, post, "oracle_diagnostic", 0.0)


def admissible_edges(res: AlignmentResult, M: int) -> np.ndarray:
    """E[i, k] = True if some admissible candidate maps local i -> anchored k. Used by the conservative
    outer approximation (Birkhoff relaxation restricted to admissible edges) for large classes."""
    E = np.zeros((res.candidates.shape[1], M), bool)
    for c in res.candidates[res.admissible]:
        E[np.arange(len(c)), c] = True
    return E


def outer_birkhoff_edges(counts, noise: NoiseModel, delta: float, M: int) -> np.ndarray:
    """Conservative edge set WITHOUT enumerating the class (large M).

    For a permutation c with c[i] = k, l(c) <= V[i, k] + sum_{i' != i} max_k' V[i', k'] =: UB(i, k).
    l_max >= l(hungarian ML) =: LB. Edge (i, k) can belong to an admissible permutation only if
    LB - UB(i, k) <= log(K/delta) with K = M!. Keeping every such edge is an OUTER approximation
    (never drops an admissible permutation's edge), hence intervals computed over it are conservative."""
    from math import lgamma
    from bcsi.alignment.synchronization import hungarian, pair_loglik_matrix
    from bcsi.alignment.synchronization import max_assignment
    V = pair_loglik_matrix(np.asarray(counts, float), noise.P)          # -inf entries kept (impossible edges)
    rowmax = V.max(1)
    ml = max_assignment(V); LB = V[np.arange(len(ml)), ml].sum()        # -inf only if no finite permutation exists
    with np.errstate(invalid="ignore"):
        UB = V + (rowmax.sum() - rowmax)[:, None]                       # -inf for impossible edges -> dropped
        keep = (LB - UB) <= lgamma(M + 1) - np.log(delta)
    keep &= np.isfinite(V)
    if not np.isfinite(LB):
        raise ValueError("no permutation has positive likelihood: the bridge noise model is rejected by the data")
    return keep
