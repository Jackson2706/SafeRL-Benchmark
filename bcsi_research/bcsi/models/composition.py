"""Module 8 - Evidence-Constrained Compositional Inference (C2).

Combines a belief (point or box), an AlignmentResult and consequence boxes into RiskEstimates.
Calibration of the output is the weakest calibration among its inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bcsi.models import risk_bounds as rb
from bcsi.records import AlignmentResult, RiskEstimate

ORDER = ["conservative_finite_sample", "approximate", "posterior_credible", "point_only", "oracle_diagnostic"]


def weakest(*labels) -> str:
    labs = ["conservative_finite_sample" if l == "exact_lr_set" else l for l in labels]
    return max(labs, key=lambda l: ORDER.index(l) if l in ORDER else len(ORDER))


@dataclass
class BeliefInput:
    point: np.ndarray                       # [M_s]
    lo: np.ndarray | None = None            # box; None -> point (degenerate box)
    hi: np.ndarray | None = None
    calibration: str = "point_only"         # "conservative_finite_sample" only for count-based exact boxes

    def box(self):
        if self.lo is None:
            return self.point, self.point
        return self.lo, self.hi


@dataclass
class ConsequenceInput:
    point: np.ndarray                       # [M] anchored consequence for one action
    lo: np.ndarray
    hi: np.ndarray
    supported: np.ndarray                   # [M] bool
    calibration: str = "conservative_finite_sample"


@dataclass
class CompositionConfig:
    mode: str = "interval"                  # "point" | "interval" | "outer_edges"
    point_alignment: str = "ml"             # "ml" | "bma"
    diagnostics: bool = True
    extra: dict = field(default_factory=dict)


def point_risk(belief: BeliefInput, align: AlignmentResult, cons: ConsequenceInput, how: str = "ml") -> float:
    """Point composition q = b^T C r (ML alignment) or the posterior average over alignments (BMA)."""
    q_k = (belief.point[None, :] * cons.point[align.candidates]).sum(1)
    if how == "bma" and align.posterior is not None:
        return float(align.posterior @ q_k)
    return float(q_k[align.ml_index])


def compose(action, belief: BeliefInput, align: AlignmentResult, cons: ConsequenceInput,
            cfg: CompositionConfig = CompositionConfig(), edges=None) -> RiskEstimate:
    pt = point_risk(belief, align, cons, "ml")
    unrestricted = point_risk(belief, align, cons, cfg.point_alignment)
    if cfg.mode == "point":
        return RiskEstimate(action, unrestricted, unrestricted, unrestricted, "point_only")
    b_lo, b_hi = belief.box()
    if cfg.mode == "outer_edges":
        if edges is None:
            raise ValueError("outer_edges mode needs an admissible edge set")
        lo, hi = rb.joint_interval_edges(b_lo, b_hi, edges, cons.lo, cons.hi)
    else:
        lo, hi = rb.joint_interval(b_lo, b_hi, align.candidates, align.admissible, cons.lo, cons.hi)
    diag = {"unrestricted": unrestricted, "point_outside_interval": not (lo - 1e-9 <= pt <= hi + 1e-9)}
    pt = min(max(pt, lo), hi)  # feasible point; an out-of-envelope point is flagged above, not hidden
    cal = weakest(belief.calibration, align.calibration, cons.calibration)
    if cfg.diagnostics:
        diag |= {
            "n_admissible_alignments": int(align.admissible.sum()),
            "belief_width": float(np.sum(np.asarray(b_hi) - np.asarray(b_lo))),
            "unsupported_mass": rb.unsupported_mass_range(b_lo, b_hi, align.candidates, align.admissible, cons.supported)
            if cfg.mode != "outer_edges" else None,
            "alignment_only_width": _alignment_only_width(belief, align, cons),
            "consequence_width": float(np.max(cons.hi - cons.lo)),
        }
    return RiskEstimate(action, pt, lo, hi, cal, diag)


def _alignment_only_width(belief, align, cons) -> float:
    q = (belief.point[None, :] * cons.point[align.candidates]).sum(1)[align.admissible]
    return float(q.max() - q.min())


# ---- hybrid categorical-continuous composition (Monte Carlo; approximate) ----
def compose_hybrid_mc(action, proto_probs, geom_sampler, consequence_fn, candidates, admissible, u, n_samples=256,
                      rng=None, cons_lo_fn=None, cons_hi_fn=None) -> RiskEstimate:
    """q_C(a) = sum_m int B^C(m, g) R(m, g, u, a) dg by Monte Carlo over g ~ geom_sampler(local m).

    Interval: min / max over admissible candidates of the MC estimate using consequence lower / upper
    functions (default: the point function). Labelled `approximate` (MC error and uncertified geometry belief)."""
    rng = rng or np.random.default_rng(0)
    cons_lo_fn = cons_lo_fn or consequence_fn; cons_hi_fn = cons_hi_fn or consequence_fn
    M_s = len(proto_probs)
    g = [geom_sampler(i, n_samples, rng) for i in range(M_s)]          # local geometry samples per prototype

    def q_for(c, fn):
        return float(sum(proto_probs[i] * np.mean(fn(c[i], g[i], u, action)) for i in range(M_s)))

    idx = np.flatnonzero(admissible)
    pts = [q_for(candidates[k], consequence_fn) for k in idx]
    lo = min(q_for(candidates[k], cons_lo_fn) for k in idx)
    hi = max(q_for(candidates[k], cons_hi_fn) for k in idx)
    return RiskEstimate(action, float(np.clip(np.median(pts), lo, hi)), lo, hi, "approximate",
                        {"mc_samples": n_samples, "n_admissible_alignments": len(idx)})
