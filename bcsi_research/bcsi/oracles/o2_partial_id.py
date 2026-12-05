"""O2 - Exact finite-model partial-identification oracle (POPULATION level; not a finite-sample set).

Theta_0 = all (belief, alignment, consequence) observationally equivalent to the truth given infinite data from the
AVAILABLE sources:
  * perception available   -> belief is the true local belief; otherwise any point of the simplex
  * bridges available      -> alignment in the true structural class (identical emission rows); otherwise any candidate
  * interaction support    -> supported anchored cells known exactly; unsupported cells anywhere in [0, 1]
[Q_L, Q_U] = min / max of q over Theta_0, computed exactly with the same LP as the finite-sample solver.
"""
from __future__ import annotations

import numpy as np

from bcsi.alignment.exact import population_identified_set
from bcsi.models.risk_bounds import joint_interval


def identified_interval(true_index, candidates, noise_P, b_local, r_a, supported, availability=(1, 1, 1)):
    hp, hb, hi = availability
    M = candidates.shape[1]
    adm = population_identified_set(true_index, candidates, noise_P, sources_present=bool(hb))
    b_lo, b_hi = (b_local, b_local) if hp else (np.zeros(M), np.ones(M))
    sup = np.asarray(supported, bool) & bool(hi)
    r_lo = np.where(sup, r_a, 0.0); r_hi = np.where(sup, r_a, 1.0)
    return joint_interval(b_lo, b_hi, candidates, adm, r_lo, r_hi)


def oracle_report(true_index, candidates, noise_P, b_local, r_a, supported, tau, eps=0.05, availability=(1, 1, 1)):
    QL, QU = identified_interval(true_index, candidates, noise_P, b_local, r_a, supported, availability)
    adm = population_identified_set(true_index, candidates, noise_P, bool(availability[1]))
    return {"Q_L": QL, "Q_U": QU, "width": QU - QL,
            "full_alignment_identified": int(adm.sum()) == 1,
            "risk_identified": (QU - QL) <= eps,
            "risk_equivalent_alignment": _risk_equiv(candidates[adm], r_a, supported),
            "decision": 1 if QU <= tau else (-1 if QL > tau else 0)}


def _risk_equiv(adm_cands, r_a, supported) -> bool:
    """True iff, for every local cell i, all population-compatible alignments either map i to the same anchored cell,
    or map it to SUPPORTED anchored cells with identical consequence values (ambiguity harmless for this action)."""
    r_a = np.asarray(r_a, float); sup = np.asarray(supported, bool)
    for col in adm_cands.T:
        if np.all(col == col[0]):
            continue
        if not (sup[col].all() and np.all(r_a[col] == r_a[col[0]])):
            return False
    return True
