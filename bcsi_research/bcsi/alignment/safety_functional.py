"""Safety-functional evaluation of an admissible alignment set (C1, section 17.2).

Statistical support (which alignments are admissible) is computed elsewhere and never modified here:
risk similarity is NOT used to override correspondence evidence.
"""
from __future__ import annotations

import numpy as np

from bcsi.records import AlignmentResult


def risk_per_candidate(b: np.ndarray, r_a: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """q_c = sum_i b_i r_a[c[i]] for each candidate c (b local belief, r_a anchored consequence vector)."""
    return (b[None, :] * r_a[candidates]).sum(1)


def alignment_interval(b, r_a, res: AlignmentResult):
    q = risk_per_candidate(np.asarray(b, float), np.asarray(r_a, float), res.candidates)[res.admissible]
    return float(q.min()), float(q.max())


def identification_status(b, r_a, res: AlignmentResult, tau: float, eps: float = 0.05, true_index=None) -> dict:
    lo, hi = alignment_interval(b, r_a, res)
    out = {
        "full_alignment": int(res.admissible.sum()) == 1,
        "risk_identified": (hi - lo) <= eps,
        "decision": 1 if hi <= tau else (-1 if lo > tau else 0),
        "q_lo": lo, "q_hi": hi, "width": hi - lo, "n_admissible": int(res.admissible.sum()),
    }
    if true_index is not None:   # evaluation-time only
        out["true_in_set"] = bool(res.admissible[true_index])
    return out


def harmless_ambiguity(b, r_a, res: AlignmentResult, tol: float = 1e-12) -> bool:
    """True iff the admissible set is ambiguous but every admissible alignment yields the same risk."""
    lo, hi = alignment_interval(b, r_a, res)
    return int(res.admissible.sum()) > 1 and (hi - lo) <= tol
