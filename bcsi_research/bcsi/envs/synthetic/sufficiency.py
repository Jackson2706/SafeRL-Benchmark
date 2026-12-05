"""Pilot P3 evidence-sufficiency world (availability cases x query types) and verification / decision worlds."""
from __future__ import annotations

import numpy as np

P_BASE = np.array([[.70, .20, .05, .05], [.20, .70, .05, .05], [.05, .05, .70, .20], [.05, .05, .20, .70]])
P_IND = np.array([[.45, .45, .05, .05], [.45, .45, .05, .05], [.05, .05, .48, .42], [.05, .05, .42, .48]])
# type: (emission P, anchored r_true, anchored support, trials per supported cell, anchored query belief)
TYPES = {
    "1_amb_identical":         (P_IND,  [.9, .9, .1, .1],   [1, 1, 1, 1], 100, [1, 0, 0, 0]),
    "2_amb_different":         (P_IND,  [.9, .1, .1, .1],   [1, 1, 1, 1], 100, [1, 0, 0, 0]),
    "3_unsupported_action":    (P_BASE, [.6, .6, .02, .02], [0, 0, 0, 0], 100, [1, 0, 0, 0]),
    "4_poorly_estimated":      (P_BASE, [.3, .3, .15, .15], [1, 1, 1, 1], 5,   [.5, 0, .5, 0]),
    "5_high_risk_identified":  (P_BASE, [.9, .9, .05, .05], [1, 1, 1, 1], 200, [1, 0, 0, 0]),
    "6_low_risk_unidentified": (P_BASE, [.9, .9, .03, .05], [1, 1, 0, 1], 100, [0, 0, 1, 0]),
    "7_mixed_support":         (P_BASE, [.9, .9, .05, .10], [1, 1, 1, 0], 100, [0, 0, .7, .3]),
    "8_low_risk_identified":   (P_BASE, [.9, .9, .05, .05], [1, 1, 1, 1], 200, [0, 0, 1, 0]),
    "9_amb_identical_low":     (P_IND,  [.05, .05, .9, .9], [1, 1, 1, 1], 200, [1, 0, 0, 0]),
}
CASES = {"A_all": (1, 1, 1), "B_no_perception": (0, 1, 1), "C_no_bridge": (1, 0, 1), "D_no_interaction": (1, 1, 0),
         "E_none": (0, 0, 0), "F_bridge_and_interaction_missing": (1, 0, 0)}


def type_spec(name: str, case: str, tau: float = 0.3, n_belief=200, n_bridge=300):
    from bcsi.envs.synthetic.finite import FiniteWorldSpec
    P, r, sup, nt, ba = TYPES[name]
    return FiniteWorldSpec(M=4, noise_P=P.tolist(), r=[r], b_anchored=ba, support=[sup], trials=nt, n_belief=n_belief,
                           bridge_budgets=(n_bridge if CASES[case][1] else 0,), tau=tau, availability=CASES[case],
                           name=f"{name}|{case}")


DECISION_TEST = dict(r=[.9, .7, .1, .2], tau=.5)     # pilot P2 decision test: threshold-side groups {0,1} vs {2,3}


class VerificationWorld:
    """Selective verification bias: true per-unit risk y; availability by mechanism; audits with capture success."""

    def __init__(self, n_units: int, rng, risk_by_kind=(0.05, 0.6), kind_p=(0.7, 0.3)):
        self.rng = rng
        self.kind = rng.choice(len(kind_p), size=n_units, p=kind_p)
        self.feature = rng.normal(size=n_units) + 0.8 * self.kind          # observable, correlated with kind
        self.y = (rng.random(n_units) < np.asarray(risk_by_kind)[self.kind]).astype(int)

    def observe(self, availability, audit=None):
        from bcsi.evidence.missingness import Availability
        av = np.array([availability.sample(self.rng, observable_feature=f, hidden_kind=k)
                       for f, k in zip(self.feature, self.kind)])
        out = {"feature": self.feature, "available": av, "y_obs": np.where(av, self.y, -1)}
        if audit is not None:
            assigned = self.rng.random(len(self.y)) < audit.assign_prob
            success = assigned & (self.rng.random(len(self.y)) < audit.capture_success)
            out |= {"audit_assigned": assigned, "audit_success": success, "y_audit": np.where(success, self.y, -1)}
        return out

    def oracle(self):
        return {"mean_risk": float(self.y.mean()), "kind": self.kind}
