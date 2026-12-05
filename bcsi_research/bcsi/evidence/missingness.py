"""Verification / secondary-observation availability mechanisms and audits.

MCAR: P(available) = p.  MAR: depends on OBSERVABLE features only.  MNAR: depends on the hidden kind
(simulator side only; the deployable model sees just the mask). Audits: assignment (randomised, known
propensity) is recorded separately from success (an informative measurement was actually obtained).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Availability:
    mechanism: str = "MCAR"        # MCAR | MAR | MNAR | always | never
    p: float = 0.5
    mar_coef: float = 2.0          # logit slope on the observable feature
    mnar_by_kind: tuple = ()       # availability probability per hidden kind (simulator only)

    def prob(self, observable_feature: float = 0.0, hidden_kind: int | None = None) -> float:
        if self.mechanism == "always":
            return 1.0
        if self.mechanism == "never":
            return 0.0
        if self.mechanism == "MCAR":
            return self.p
        if self.mechanism == "MAR":
            lo = np.log(self.p / (1 - self.p)) + self.mar_coef * observable_feature
            return float(1 / (1 + np.exp(-lo)))
        if self.mechanism == "MNAR":
            if hidden_kind is None:
                raise ValueError("MNAR availability is simulated from the hidden kind (env side only)")
            return float(self.mnar_by_kind[hidden_kind])
        raise ValueError(self.mechanism)

    def sample(self, rng, **kw) -> bool:
        return bool(rng.random() < self.prob(**kw))


@dataclass
class AuditDesign:
    assign_prob: float = 0.05      # randomised, known propensity
    capture_success: float = 1.0   # P(informative measurement | assigned); may depend on hidden state (env side)

    def assign(self, rng) -> bool:
        return bool(rng.random() < self.assign_prob)


def ipw_mean(values, available, propensity):
    """Horvitz-Thompson / IPW mean of a quantity observed only when available. Valid under MAR with correct
    propensities; biased under MNAR (documented, pilot P3-missing)."""
    v = np.asarray(values, float); a = np.asarray(available, bool); p = np.asarray(propensity, float)
    return float(np.sum(np.where(a, v / p, 0.0)) / len(v))


def audit_estimate(outcomes, assigned, success):
    """Mean outcome among SUCCESSFUL audits plus the success rate among assigned units. If success depends on the
    hidden state the estimate is biased; report both numbers, never only the first."""
    o = np.asarray(outcomes, float); a = np.asarray(assigned, bool); s = np.asarray(success, bool) & a
    return {"mean_successful": float(o[s].mean()) if s.any() else float("nan"),
            "success_rate_given_assigned": float(s.sum() / max(a.sum(), 1)), "n_assigned": int(a.sum())}
