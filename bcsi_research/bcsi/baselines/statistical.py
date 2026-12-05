"""Statistical / finite-model scientific baselines (B10-B14 and internal controls).

All operate on the SAME inputs as finite BCSI (bridge counts, belief counts / beliefs, executed consequence counts)
so comparisons are information-matched by construction. None of them is a complete RL agent.
"""
from __future__ import annotations

import numpy as np

from bcsi.alignment import bayesian
from bcsi.alignment.confidence_sets import lr_set, no_bridge_set
from bcsi.alignment.exact import candidate_class, structural_classes
from bcsi.alignment.likelihood import NoiseModel
from bcsi.alignment.synchronization import hard_ml, spectral_sync
from bcsi.models import risk_bounds as rb
from bcsi.pipeline import FiniteBCSI, FiniteBCSIConfig
from bcsi.records import RiskEstimate


def _point_cons(k, n):
    k = np.asarray(k, float); n = np.asarray(n, float)
    return (k + 1) / (n + 2)


# ---- B11: standard permutation synchronization + point risk ----
def b11_hard_sync_point(belief_point, bridge_counts, noise: NoiseModel, cons_counts: dict):
    """Hard ML alignment (Hungarian), point belief, Beta-mean consequences -> point risk per action (no interval)."""
    M = len(belief_point)
    perm = hard_ml(bridge_counts, noise.P) if np.sum(bridge_counts) > 0 else np.arange(M)   # no bridges: identity guess
    out = {}
    for a, (k, n) in cons_counts.items():
        q = float(np.asarray(belief_point) @ _point_cons(k, n)[perm])
        out[a] = RiskEstimate(a, q, q, q, "point_only", {"alignment": perm.tolist()})
    return out


# ---- B12: Bayesian model averaging over alignments (credible, not confidence) ----
def b12_bma(belief_counts, bridge_counts, noise: NoiseModel, cons_counts: dict, tau: float, level: float = 0.95,
            n_draws: int = 2000, rng=None, belief_prior=1.0, cons_prior=(1.0, 1.0)):
    """Posterior over (alignment, belief, consequences) under explicit priors (Dirichlet belief, Beta consequences,
    uniform alignments); sampling-based. Returns RiskEstimates with an equal-tailed credible interval and the
    threshold-side posterior mass in diagnostics (decision rule `bayesian.threshold_side_decision`)."""
    rng = rng or np.random.default_rng(0)
    M = len(belief_counts); cands = candidate_class(M, M)
    post = bayesian.posterior(lr_set(bridge_counts, noise, cands, 0.05).loglik) if np.sum(bridge_counts) > 0 else np.full(len(cands), 1 / len(cands))
    ks = rng.choice(len(cands), size=n_draws, p=post)
    bs = rng.dirichlet(np.asarray(belief_counts, float) + belief_prior, size=n_draws)
    out = {}
    for a, (k, n) in cons_counts.items():
        k = np.asarray(k, float); n = np.asarray(n, float)
        rs = rng.beta(k + cons_prior[0], n - k + cons_prior[1], size=(n_draws, M))
        q = np.einsum("dm,dm->d", bs, rs[np.arange(n_draws)[:, None], cands[ks]])
        lo, hi = np.quantile(q, [(1 - level) / 2, (1 + level) / 2])
        p_safe = float((q <= tau).mean())
        out[a] = RiskEstimate(a, float(np.clip(q.mean(), lo, hi)), float(lo), float(hi), "posterior_credible",
                              {"unrestricted": float(q.mean()), "p_safe": p_safe, "p_unsafe": 1 - p_safe,
                               "decision": 1 if p_safe >= level else (-1 if 1 - p_safe >= level else 0)})
    return out


# ---- B13-LR: equivalence control (must equal finite BCSI numerically) ----
def b13_lr(belief_counts, bridge_counts, noise: NoiseModel, cons_counts: dict, delta: float = 0.05, tau: float = 0.3):
    """Standard query-independent multi-source likelihood scoring that RETAINS all LR-admissible mappings, followed by
    the shared robust bound solver. By construction this is finite BCSI; the parity test in
    tests/test_equivalence_b13.py asserts identical intervals. Reported as an equivalence control, not a competitor."""
    model = FiniteBCSI(FiniteBCSIConfig(M=len(belief_counts), delta=delta, filter={"tau": tau}), noise)
    est, _ = model.infer(belief_counts, bridge_counts, cons_counts)
    return est


# ---- B13-Spectral: different synchronization + robust bounds (own, approximate uncertainty set) ----
def b13_spectral(belief_counts, pairwise_counts: dict, sizes: dict, anchor: str, noise: NoiseModel, cons_counts: dict,
                 delta: float = 0.05, n_boot: int = 200, rng=None, source: str = "P"):
    """Spectral multi-source synchronization; uncertainty set = alignments returned by a nonparametric bootstrap of
    the bridge records (APPROXIMATE: no finite-sample guarantee), then the shared robust bound solver."""
    rng = rng or np.random.default_rng(0)
    M = sizes[anchor]; cands = candidate_class(M, M)
    index = {tuple(c): i for i, c in enumerate(cands)}
    adm = np.zeros(len(cands), bool)
    for _ in range(n_boot):
        boot = {}
        for key, c in pairwise_counts.items():
            c = np.asarray(c, float); N = int(c.sum())
            boot[key] = rng.multinomial(N, (c / N).ravel()).reshape(c.shape) if N else c
        perm = spectral_sync(boot, sizes, anchor)[source]
        adm[index[tuple(perm)]] = True
    d = rb.split_delta(delta, components=("belief", "consequence"))
    b_lo, b_hi = rb.belief_box_from_counts(belief_counts, d["belief"])
    out = {}
    for a, (k, n) in cons_counts.items():
        sup = np.asarray(n) >= 1
        r_lo, r_hi = rb.consequence_box(k, n, sup, d["consequence"] / len(cons_counts))
        lo, hi = rb.joint_interval(b_lo, b_hi, cands, adm, r_lo, r_hi)
        out[a] = RiskEstimate(a, float((lo + hi) / 2), lo, hi, "approximate", {"n_bootstrap_alignments": int(adm.sum())})
    return out


# ---- B14: deep-ensemble safety critic -> see bcsi/baselines/contextual.py (EnsembleCritic) ----

# ---- internal controls ----
def known_alignment_composition(belief_point, true_perm, cons_counts: dict):
    """Diagnostic upper reference: composition with the TRUE alignment (oracle-supervision diagnostic only)."""
    out = {}
    for a, (k, n) in cons_counts.items():
        q = float(np.asarray(belief_point) @ _point_cons(k, n)[true_perm])
        out[a] = RiskEstimate(a, q, q, q, "oracle_diagnostic")
    return out


def risk_weighted_sync(bridge_counts, noise: NoiseModel, cons_point_by_action: dict, belief_point, weight: float = 1.0):
    """Control that LETS RISK SIMILARITY OVERRIDE correspondence evidence (what BCSI must not do): picks the
    alignment maximising loglik - weight * risk-dispersion. Exists to demonstrate the failure mode."""
    M = len(belief_point); cands = candidate_class(M, M)
    l = lr_set(bridge_counts, noise, cands, 0.05).loglik
    disp = np.zeros(len(cands))
    for r in cons_point_by_action.values():
        q = (np.asarray(belief_point)[None] * np.asarray(r)[cands]).sum(1); disp += (q - q.mean()) ** 2
    return cands[int(np.argmax(l - weight * disp))]


def safety_equivalence_aggregation(bridge_counts, noise: NoiseModel, belief_point, cons_counts: dict, delta: float = 0.05):
    """Aggregate over the LR set's structural (observationally equivalent) classes: report per-class risk and the
    interval across classes. Equals the alignment-only interval with a point belief and point consequences."""
    M = len(belief_point); cands = candidate_class(M, M)
    res = lr_set(bridge_counts, noise, cands, delta) if np.sum(bridge_counts) > 0 else no_bridge_set(cands)
    lab = structural_classes(cands, noise.P)
    out = {}
    for a, (k, n) in cons_counts.items():
        r = _point_cons(k, n)
        q = (np.asarray(belief_point)[None] * r[cands]).sum(1)
        per = {int(c): (float(q[(lab == c) & res.admissible].min()), float(q[(lab == c) & res.admissible].max()))
               for c in np.unique(lab[res.admissible])}           # extrema within each class (C3 blocker 5)
        lo = min(v[0] for v in per.values()); hi = max(v[1] for v in per.values())
        out[a] = RiskEstimate(a, float(np.clip(q[res.ml_index], lo, hi)), lo, hi, "point_only", {"per_class": per})
    return out
