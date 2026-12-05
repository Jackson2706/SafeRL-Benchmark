"""Bridge likelihood models.

Convention (used everywhere in BCSI): a candidate alignment is an integer array `c` of length M_s with
c[i] = anchored prototype that local prototype i corresponds to. A bridge record (local i, anchor code j)
has likelihood P[c[i], j] where P[k, j] = P(recorded anchor code j | true anchored prototype k).

counts[i, j] = number of bridge records with local code i and recorded anchor code j.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NoiseModel:
    P: np.ndarray            # [M, M] row-stochastic
    kind: str                # "known" | "estimated" | "assumed"

    @property
    def calibration(self) -> str:
        # Only a known (correctly specified) model supports the finite-sample LR-set guarantee (A-B1).
        return "exact_lr_set" if self.kind == "known" else "approximate"

    @staticmethod
    def symmetric(M: int, eps: float, kind: str = "known") -> "NoiseModel":
        if not 0 <= eps < 1:
            raise ValueError("eps must be in [0, 1)")
        P = np.full((M, M), eps / (M - 1)) if M > 1 else np.ones((1, 1))
        np.fill_diagonal(P, 1 - eps)
        return NoiseModel(P, kind)

    @staticmethod
    def from_matrix(P, kind: str = "known") -> "NoiseModel":
        P = np.asarray(P, float)
        if P.ndim != 2 or P.shape[0] != P.shape[1] or not np.allclose(P.sum(1), 1) or (P < 0).any():
            raise ValueError("noise matrix must be square and row-stochastic")
        return NoiseModel(P, kind)

    @staticmethod
    def estimate_symmetric(counts_by_quality, M: int, prior=(1.0, 1.0)) -> "NoiseModel":
        """Approximate: plug-in estimate of eps from records whose anchor is independently verified.
        `counts_by_quality` is (n_agree, n_total). The result is labelled `estimated` -> approximate calibration."""
        agree, total = counts_by_quality
        eps = (total - agree + prior[0]) / (total + prior[0] + prior[1])
        return NoiseModel.symmetric(M, float(min(eps, 0.999)), kind="estimated")


def bridge_counts(records, M_s: int, M: int, source: str, min_quality: float = 0.0) -> np.ndarray:
    """Aggregate BridgeRecords of one source into a [M_s, M] count matrix."""
    n = np.zeros((M_s, M))
    for r in records:
        if r.source == source and r.quality >= min_quality:
            if not (0 <= int(r.local_code) < M_s and 0 <= int(r.anchor_code) < M):
                continue                     # e.g. CLEAR read by a corrupted physical bridge: not a prototype code
            n[int(r.local_code), int(r.anchor_code)] += 1
    return n


def loglik(counts, noise: NoiseModel, candidates: np.ndarray) -> np.ndarray:
    """l(c) = sum_i sum_j counts[i, j] log P[c[i], j] for each candidate row c. Exact, vectorised.

    Zero-probability entries with zero counts contribute 0 (0 * log 0 := 0); with positive counts -inf.
    """
    counts = np.asarray(counts, float)
    with np.errstate(divide="ignore"):
        logP = np.log(noise.P)
    # V[i, k] = sum_j counts[i, j] log P[k, j], with 0 * -inf := 0
    V = np.where(counts[:, None, :] > 0, counts[:, None, :] * logP[None, :, :], 0.0).sum(-1)
    M_s = counts.shape[0]
    return V[np.arange(M_s)[None, :], candidates].sum(1)


def loglik_multi(counts_list, noises, candidates_list):
    """Several sources aligned independently to the anchor: returns a list of per-source log-likelihoods."""
    return [loglik(c, n, cand) for c, n, cand in zip(counts_list, noises, candidates_list)]
