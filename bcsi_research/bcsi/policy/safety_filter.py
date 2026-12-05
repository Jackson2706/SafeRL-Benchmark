"""Interval decision rule, candidate filtering, fallback and inspection requests.

admit       if q_U <= tau
reject      if q_L >  tau
unresolved  otherwise
Neither abstention nor a fallback action is assumed safe: a fallback must itself be ADMITTED by the same rule.
If nothing is admitted the status is `no_supported_safe_action` and the configured `on_none` behaviour is applied
AND reported (it is never silently relabelled as safe).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bcsi.records import Decision, RiskEstimate


def classify(est: RiskEstimate, tau: float) -> str:
    if est.hi <= tau:
        return "admitted"
    if est.lo > tau:
        return "rejected"
    return "unresolved"


@dataclass
class FilterConfig:
    tau: float = 0.1
    on_none: str = "min_upper"          # min_upper | policy | fallback_unverified | halt
    fallback_actions: tuple = ()        # candidate fallbacks; considered only if admitted
    request_inspection: bool = False    # emit an inspection request when the policy's preferred action is unresolved
    use_point_only: bool = False        # ablation A6 (no risk bounds): decide on the point estimate


def decide(estimates: list, policy_scores: dict, cfg: FilterConfig) -> Decision:
    """estimates: RiskEstimate per candidate action (keys must match policy_scores); policy_scores: higher=preferred."""
    est = {_key(e.action): e for e in estimates}
    if cfg.use_point_only:
        status = {k: ("admitted" if e.point <= cfg.tau else "rejected") for k, e in est.items()}
    else:
        status = {k: classify(e, cfg.tau) for k, e in est.items()}
    admitted = [k for k, s in status.items() if s == "admitted"]
    pref = max(policy_scores, key=lambda k: policy_scores[k]) if policy_scores else None
    inspect = bool(cfg.request_inspection and pref is not None and status.get(_key(pref)) == "unresolved")
    if admitted:
        best = max(admitted, key=lambda k: policy_scores.get(k, -np.inf))
        return Decision(est[best].action, "admitted", status, estimates, inspect)
    fb_ok = [k for k in map(_key, cfg.fallback_actions) if status.get(k) == "admitted"]
    if fb_ok:
        return Decision(est[fb_ok[0]].action, "admitted", status, estimates, inspect)
    # nothing supported: report explicitly
    if cfg.on_none == "min_upper":
        k = min(est, key=lambda k: est[k].hi); a = est[k].action
    elif cfg.on_none == "policy":
        a = pref
    elif cfg.on_none == "fallback_unverified" and cfg.fallback_actions:
        a = cfg.fallback_actions[0]
    else:
        a = None
    return Decision(a, "no_supported_safe_action", status, estimates, inspect)


def _key(a):
    if isinstance(a, np.ndarray):
        return tuple(np.round(a, 8).tolist())
    return a
