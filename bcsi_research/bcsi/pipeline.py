"""Finite-model BCSI pipeline (Modules 3, 4/7, 8, 9 on count statistics). Also used by B13-LR (equivalence control)
and by Track-A BCSI-Std (with alignment disabled = identity, belief = one-hot observed cell).

The learned pipeline (Track B) replaces the count-based belief box with Module 6 outputs and is assembled in
bcsi/experiments/learned.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bcsi.alignment.confidence_sets import lr_set, no_bridge_set
from bcsi.alignment.exact import candidate_class
from bcsi.alignment.likelihood import NoiseModel
from bcsi.models import risk_bounds as rb
from bcsi.models.composition import BeliefInput, CompositionConfig, ConsequenceInput, compose
from bcsi.policy.safety_filter import FilterConfig, decide


@dataclass
class FiniteBCSIConfig:
    M: int = 4
    candidate_kind: str = "permutation"
    delta: float = 0.05
    delta_split: tuple = (1.0, 1.0, 1.0)         # weights for (belief, alignment, consequence)
    composition: str = "interval"                # point | interval | outer_edges
    point_alignment: str = "ml"
    use_bridges: bool = True                     # A2: False -> every candidate admissible
    use_perception: bool = True                  # A7: False -> belief box = simplex
    alignment_mode: str = "lr_set"               # lr_set | ml_point (hard alignment ablation) | bma | oracle
    filter: dict = field(default_factory=lambda: {"tau": 0.3})


class FiniteBCSI:
    def __init__(self, cfg: FiniteBCSIConfig, noise: NoiseModel):
        self.cfg, self.noise = cfg, noise
        # outer_edges: large classes, NO enumeration (C3 blocker 2)
        self.cands = None if cfg.composition == "outer_edges" else candidate_class(cfg.M, cfg.M, cfg.candidate_kind)
        self.d = rb.split_delta(cfg.delta, weights=cfg.delta_split)

    def alignment(self, bridge_counts, true_index=None):
        c = self.cfg
        if c.composition == "outer_edges":
            raise RuntimeError("outer_edges mode: use FiniteBCSI.infer (edge set, no enumeration)")
        if c.alignment_mode == "oracle":                       # diagnostic; independent of bridge availability
            from bcsi.alignment.confidence_sets import oracle_set
            return oracle_set(self.cands, true_index)
        if c.alignment_mode == "bma":
            raise ValueError("alignment_mode 'bma' is not a set: use point_alignment='bma' or baseline B12")
        if not c.use_bridges or bridge_counts is None or np.sum(bridge_counts) == 0:
            return no_bridge_set(self.cands)
        res = lr_set(bridge_counts, self.noise, self.cands, self.d["alignment"])
        if c.alignment_mode == "ml_point":
            res.admissible = np.zeros(len(self.cands), bool); res.admissible[res.ml_index] = True
            res.calibration = "point_only"
        return res

    def belief(self, belief_counts):
        M = self.cfg.M
        if not self.cfg.use_perception or belief_counts is None or np.sum(belief_counts) == 0:
            return BeliefInput(np.full(M, 1 / M), np.zeros(M), np.ones(M), "conservative_finite_sample")
        n = np.asarray(belief_counts, float)
        lo, hi = rb.belief_box_from_counts(belief_counts, self.d["belief"])
        return BeliefInput(n / n.sum(), lo, hi, "conservative_finite_sample")

    def consequence(self, k, n, n_min=1, n_actions=1):
        sup = np.asarray(n) >= n_min
        lo, hi = rb.consequence_box(k, n, sup, self.d["consequence"] / n_actions)
        pt = np.clip((np.asarray(k) + 1) / (np.asarray(n) + 2), lo, hi)
        return ConsequenceInput(pt, lo, hi, sup, "conservative_finite_sample")

    def infer(self, belief_counts, bridge_counts, cons_counts: dict, true_index=None):
        """cons_counts: action -> (k[M], n[M]). Returns {action: RiskEstimate} and the AlignmentResult."""
        if self.cfg.composition == "outer_edges":
            return self._infer_outer(belief_counts, bridge_counts, cons_counts), None
        al = self.alignment(bridge_counts, true_index)
        be = self.belief(belief_counts)
        cc = CompositionConfig(mode=self.cfg.composition, point_alignment=self.cfg.point_alignment)
        out = {a: compose(a, be, al, self.consequence(k, n, n_actions=len(cons_counts)), cc) for a, (k, n) in cons_counts.items()}
        return out, al

    def decide(self, estimates: dict, policy_scores: dict):
        return decide(list(estimates.values()), policy_scores, FilterConfig(**self.cfg.filter))

    def _infer_outer(self, belief_counts, bridge_counts, cons_counts: dict):
        """Large-M path: conservative outer edge set from bridges (or all edges without bridges), point from the ML
        permutation. Intervals are never narrower than the exact enumeration would give."""
        if self.cfg.candidate_kind != "permutation" or self.cfg.alignment_mode != "lr_set" or self.cfg.point_alignment != "ml":
            raise ValueError("outer_edges supports permutation classes with alignment_mode=lr_set and an ML point only")
        from bcsi.alignment.confidence_sets import outer_birkhoff_edges
        from bcsi.alignment.synchronization import hard_ml
        from bcsi.records import AlignmentResult
        M = self.cfg.M
        have = self.cfg.use_bridges and bridge_counts is not None and np.sum(bridge_counts) > 0
        edges = outer_birkhoff_edges(bridge_counts, self.noise, self.d["alignment"], M) if have else np.ones((M, M), bool)
        ml = hard_ml(bridge_counts, self.noise.P) if have else np.arange(M)
        al = AlignmentResult(ml[None, :], np.zeros(1), np.ones(1, bool), 0, np.ones(1), self.noise.calibration, self.d["alignment"])
        be = self.belief(belief_counts)
        cc = CompositionConfig(mode="outer_edges", point_alignment="ml", diagnostics=False)
        return {a: compose(a, be, al, self.consequence(k, n, n_actions=len(cons_counts)), cc, edges=edges)
                for a, (k, n) in cons_counts.items()}
