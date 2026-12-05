"""Exact enumeration of candidate alignment classes and structural (observational) equivalence."""
from __future__ import annotations

import itertools
from math import factorial

import numpy as np

MAX_ENUM = factorial(8)  # 40320


def candidate_class(M_s: int, M: int, kind: str = "permutation") -> np.ndarray:
    """Rows are candidate maps local -> anchored.
    permutation: M_s == M, bijections.  injective: M_s <= M.  function: any map (M^M_s; capped)."""
    if kind == "permutation":
        if M_s != M:
            raise ValueError("permutation class requires equal cardinality")
        n = factorial(M)
        it = itertools.permutations(range(M))
    elif kind == "injective":
        if M_s > M:
            raise ValueError("injective class requires M_s <= M")
        n = factorial(M) // factorial(M - M_s)
        it = itertools.permutations(range(M), M_s)
    elif kind == "function":
        n = M ** M_s
        it = itertools.product(range(M), repeat=M_s)
    else:
        raise ValueError(kind)
    if n > MAX_ENUM:
        raise ValueError(f"class size {n} exceeds exact-enumeration limit {MAX_ENUM}; use confidence_sets.outer_birkhoff")
    return np.array(list(it), dtype=int).reshape(n, M_s)


def structural_classes(candidates: np.ndarray, noise_P: np.ndarray, decimals: int | None = None) -> np.ndarray:
    """Group candidates that induce identical bridge-likelihood functions for EVERY count matrix.

    Two maps c, c' are observationally equivalent iff P[c[i], :] == P[c'[i], :] row-wise for all i.
    Returns an integer class label per candidate. Exact equality by default (decimals=None)."""
    P = noise_P if decimals is None else np.round(noise_P, decimals)
    _, row_id = np.unique(P, axis=0, return_inverse=True)           # identical emission rows share an id
    sig = row_id.reshape(-1)[candidates]                              # [K, M_s]
    _, labels = np.unique(sig, axis=0, return_inverse=True)
    return labels.reshape(-1)


def population_identified_set(true_candidate_index: int, candidates, noise_P, sources_present: bool = True):
    """Population-level (infinite-bridge) set Theta_0 restricted to the alignment component.

    With no bridge source, every candidate is observationally compatible."""
    if not sources_present:
        return np.ones(len(candidates), bool)
    lab = structural_classes(candidates, noise_P)
    return lab == lab[true_candidate_index]
