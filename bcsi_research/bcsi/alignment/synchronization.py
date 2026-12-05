"""Hard and relaxed synchronization baselines (statistical correspondence only; no risk information).

`hard_ml` = maximum-likelihood assignment (Hungarian on the per-pair log-likelihood matrix).
`spectral_sync` = multi-source permutation synchronization (Pachauri et al., 2013 style) over pairwise
count matrices; `sinkhorn` = doubly-stochastic relaxation.
"""
from __future__ import annotations

import numpy as np


def hungarian(cost: np.ndarray) -> np.ndarray:
    """Minimum-cost assignment for a square cost matrix (O(n^3), no scipy). Returns col index per row."""
    C = np.asarray(cost, float); n = C.shape[0]
    if C.shape != (n, n):
        raise ValueError("square matrix required")
    u = np.zeros(n + 1); v = np.zeros(n + 1); p = np.zeros(n + 1, int); way = np.zeros(n + 1, int)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = np.full(n + 1, np.inf); used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True; i0 = p[j0]; delta = np.inf; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    out = np.zeros(n, int)
    for j in range(1, n + 1):
        if p[j] > 0:
            out[p[j] - 1] = j - 1
    return out


def pair_loglik_matrix(counts: np.ndarray, noise_P: np.ndarray) -> np.ndarray:
    """V[i, k] = sum_j counts[i, j] log P[k, j] (score of mapping local i -> anchored k)."""
    with np.errstate(divide="ignore"):
        logP = np.log(noise_P)
    return np.where(counts[:, None, :] > 0, counts[:, None, :] * logP[None], 0.0).sum(-1)


def max_assignment(V: np.ndarray) -> np.ndarray:
    """argmax_c sum_i V[i, c[i]] with -inf (impossible) entries handled LEXICOGRAPHICALLY: an impossible edge costs
    more than the whole finite range, so any permutation with fewer impossible edges wins (C3 blocker 2)."""
    V = np.asarray(V, float); fin = np.isfinite(V)
    span = float(np.abs(V[fin]).sum()) + 1.0 if fin.any() else 1.0
    return hungarian(np.where(fin, -V, span))


def hard_ml(counts: np.ndarray, noise_P: np.ndarray) -> np.ndarray:
    """ML permutation. Ties are broken by the assignment solver (deterministic, documented)."""
    return max_assignment(pair_loglik_matrix(counts, noise_P))


def sinkhorn(counts: np.ndarray, noise_P: np.ndarray, temperature: float = 1.0, iters: int = 200) -> np.ndarray:
    """Doubly-stochastic relaxation exp(V / T) projected by Sinkhorn iterations. A point estimate, not a set."""
    V = pair_loglik_matrix(counts, noise_P)
    V = V / max(temperature, 1e-8)
    fin = np.isfinite(V)
    rowmax = np.where(fin.any(1), np.where(fin, V, -np.inf).max(1), 0.0)
    K = np.where(fin, np.exp(np.where(fin, V, 0.0) - rowmax[:, None]), 0.0)    # per-row stabilisation (C3)
    K[~fin.any(1)] = 1.0                                                     # rows with no finite entry: uniform
    for _ in range(iters):
        K = K / np.maximum(K.sum(1, keepdims=True), 1e-300); K = K / np.maximum(K.sum(0, keepdims=True), 1e-300)
    return K                                     # finite iterations: row sums approximate (point estimate only)


def spectral_sync(pairwise: dict, sizes: dict, anchor: str) -> dict:
    """Multi-source synchronization. pairwise[(s, t)] = [M_s, M_t] co-occurrence count matrix.
    Builds the block matrix of row-normalised soft correspondences, takes the top-M eigenvectors, and rounds
    each source block to a permutation into the anchor frame with the Hungarian algorithm. Equal sizes required."""
    names = list(sizes); M = sizes[anchor]
    if any(sizes[s] != M for s in names):
        raise ValueError("spectral_sync requires equal prototype counts")
    off = {s: i * M for i, s in enumerate(names)}; N = M * len(names)
    W = np.zeros((N, N))
    for s in names:
        W[off[s]:off[s] + M, off[s]:off[s] + M] = np.eye(M)
    for (s, t), c in pairwise.items():
        c = np.asarray(c, float)
        if c.sum() == 0:
            continue
        S = c / np.maximum(c.sum(1, keepdims=True), 1e-12)
        W[off[s]:off[s] + M, off[t]:off[t] + M] = S; W[off[t]:off[t] + M, off[s]:off[s] + M] = S.T
    vals, vecs = np.linalg.eigh((W + W.T) / 2)
    U = vecs[:, -M:]
    Ua = U[off[anchor]:off[anchor] + M]
    out = {}
    for s in names:
        G = U[off[s]:off[s] + M] @ Ua.T                     # [M_s, M_anchor] similarity
        out[s] = hungarian(-G)
    return out
