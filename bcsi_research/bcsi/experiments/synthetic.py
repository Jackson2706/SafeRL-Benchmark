"""Track C experiments on analytical worlds: I (weak alignment), J (evidence sufficiency + verification bias) and the
synthetic part of H (known-interface composition). Every method receives identical count statistics.

Rows are written as JSONL (one row per replication x budget x method x action) - raw data, aggregated later.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bcsi.alignment.likelihood import NoiseModel
from bcsi.baselines import statistical as S
from bcsi.envs.synthetic.finite import FinitePrototypeWorld, FiniteWorldSpec, KnownInterfaceSpec, KnownInterfaceWorld
from bcsi.envs.synthetic.sufficiency import CASES, TYPES, VerificationWorld, type_spec
from bcsi.evidence.missingness import Availability, AuditDesign, audit_estimate, ipw_mean
from bcsi.oracles import o1_known_interface as O1
from bcsi.oracles.o2_partial_id import oracle_report
from bcsi.pipeline import FiniteBCSI, FiniteBCSIConfig


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return str(x)


class RowWriter:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True); self.f = open(path, "w")

    def write(self, **row):
        self.f.write(json.dumps(row, default=_jsonable) + "\n")

    def close(self):
        self.f.close()


# ---------------- Experiment I: weak alignment ----------------
def symmetric_block_noise(M: int, w_in: float, w_out: float, block: int = 2):
    """Confusable pairs (blocks) with within-block weight w_in, off-block w_out; rows normalised."""
    P = np.full((M, M), w_out)
    for b in range(0, M, block):
        P[b:b + block, b:b + block] = w_in
    np.fill_diagonal(P, 1.0)
    return P / P.sum(1, keepdims=True)


def run_I(cfg: dict, rng_data, rng_base, out_path):
    """cfg keys: M, regimes {name: {noise: [[...]] | {w_in, w_out}, r: [[A x M]], tau, b_anchored}}, coverages,
    max_bridges, reps, delta, methods."""
    W = RowWriter(out_path)
    M = cfg["M"]; delta = cfg.get("delta", 0.05)
    budgets = [int(round(c * cfg["max_bridges"])) for c in cfg["coverages"]]
    for name, reg in cfg["regimes"].items():
        P = np.asarray(reg["noise"]) if isinstance(reg["noise"], list) else symmetric_block_noise(M, **reg["noise"])
        r = np.asarray(reg["r"], float); A = len(r)
        spec = FiniteWorldSpec(M=M, noise_P=P.tolist(), r=r.tolist(), b_anchored=reg["b_anchored"],
                               support=np.ones_like(r, bool).tolist(), trials=reg.get("trials", 10**6),
                               bridge_budgets=tuple(budgets), tau=reg["tau"],
                               noise_P_gen=reg.get("noise_gen"))
        # a different generating law (misspecification stress) means the fitted law is only ASSUMED (C3)
        noise = NoiseModel.from_matrix(P, kind="known" if reg.get("noise_gen") is None else "assumed")
        for rep in range(cfg["reps"]):
            w = FinitePrototypeWorld(spec, rng_data); orc = w.oracle()
            counts = w.bridge_counts_nested()
            exact_belief = w.b_local            # Experiment I isolates alignment: belief and consequences are known
            for N in budgets:
                c = counts[N]
                # whole delta to alignment (belief/consequence are exact here, so no budget is spent on them)
                model = FiniteBCSI(FiniteBCSIConfig(M=M, delta=delta, delta_split=(0, 1, 0), filter={"tau": reg["tau"]}), noise)
                al = model.alignment(c)
                for a in range(A):
                    from bcsi.alignment.safety_functional import identification_status
                    st = identification_status(exact_belief, r[a], al, reg["tau"], cfg.get("eps", 0.05), orc["true_index"])
                    rep_o2 = oracle_report(orc["true_index"], w.cands, P, exact_belief, r[a], np.ones(M, bool), reg["tau"])
                    tq = orc["q_true"][a]; td = 1 if tq <= reg["tau"] else -1
                    cov = st["q_lo"] - 1e-12 <= tq <= st["q_hi"] + 1e-12
                    W.write(exp="I", regime=name, M=M, rep=rep, N=N, action=a, method="BCSI_lr_set", **st,
                            q_true=tq, true_decision=td, covers=cov,
                            risk_identified_covering=bool(st["risk_identified"] and cov),   # protocol definition
                            decision_identified=bool(st["decision"] != 0 and st["decision"] == td),
                            calibration=al.calibration, oracle_width=rep_o2["width"], oracle_decision=rep_o2["decision"])
                    # B11 hard sync / B12 BMA (point belief, known consequences)
                    # B11 with the SAME exact belief and consequence vector as BCSI (no pseudo-counts; C3)
                    from bcsi.alignment.synchronization import hard_ml
                    perm = hard_ml(c, P) if c.sum() > 0 else np.arange(M)
                    q11 = float(exact_belief @ r[a][perm]); d11 = 1 if q11 <= reg["tau"] else -1
                    W.write(exp="I", regime=name, M=M, rep=rep, N=N, action=a, method="B11_hard_sync", q_lo=q11, q_hi=q11,
                            width=0.0, decision=d11, decision_identified=bool(d11 == td), q_true=tq, true_decision=td,
                            covers=abs(q11 - tq) < 1e-9)
                    post = al.posterior if al.posterior is not None else np.full(len(al.candidates), 1 / len(al.candidates))
                    qk = (exact_belief[None] * r[a][al.candidates]).sum(1)
                    from bcsi.alignment.bayesian import threshold_side_decision
                    d12 = threshold_side_decision(post, qk, reg["tau"], 1 - delta)
                    W.write(exp="I", regime=name, M=M, rep=rep, N=N, action=a, method="B12_bma_threshold_mass",
                            q_point=float(post @ qk), decision=d12, decision_identified=bool(d12 != 0 and d12 == td),
                            q_true=tq, true_decision=td)
    W.close()


# ---------------- Experiment J: evidence sufficiency ----------------
def run_J(cfg: dict, rng_data, rng_base, out_path):
    W = RowWriter(out_path); delta = cfg.get("delta", 0.05); tau = cfg.get("tau", 0.3)
    for typ in cfg.get("types", list(TYPES)):
        for case in cfg.get("cases", list(CASES)):
            spec = type_spec(typ, case, tau)
            noise = NoiseModel.from_matrix(spec.noise_P)
            for rep in range(cfg["reps"]):
                w = FinitePrototypeWorld(spec, rng_data); orc = w.oracle()
                bc = w.belief_counts(); br = w.bridge_counts_nested()[spec.bridge_budgets[0]]; k, n = w.consequence_counts()
                cons = {0: (k[0], n[0])}
                m = FiniteBCSI(FiniteBCSIConfig(M=4, delta=delta, filter={"tau": tau}), noise)
                est, al = m.infer(bc, br, cons)
                o2 = oracle_report(orc["true_index"], w.cands, np.asarray(spec.noise_P), orc["b_local"], w.r[0], w.sup[0], tau,
                                   availability=spec.availability)
                tq = float(orc["q_true"][0]); e = est[0]
                # support-specific label (C3): the query puts anchored belief mass on an unsupported cell, or
                # interaction evidence is missing; population NON-IDENTIFICATION is a separate label
                b_anch = np.asarray(spec.b_anchored, float)
                unsup = bool(spec.availability[2] == 0 or ((b_anch > 0) & ~np.asarray(spec.support[0], bool)).any())
                base = dict(exp="J", type=typ, case=case, rep=rep, q_true=tq, oracle_lo=o2["Q_L"], oracle_hi=o2["Q_U"],
                            unsupported=unsup, nonidentified=bool(o2["width"] > cfg.get("eps", 0.05)))
                W.write(**base, method="BCSI", lo=e.lo, hi=e.hi, point=e.point, **{k_: v for k_, v in e.diagnostics.items() if k_ != "unsupported_mass"})
                for name, out in (("B12_bma", S.b12_bma(bc, br, noise, cons, tau, 1 - delta, rng=rng_base)),
                                  ("B11_hard_sync", S.b11_hard_sync_point(bc / max(bc.sum(), 1) if bc.sum() else np.full(4, .25), br, noise, cons))):
                    W.write(**base, method=name, lo=out[0].lo, hi=out[0].hi, point=out[0].point,
                            **{k_: out[0].diagnostics.get(k_) for k_ in ("p_safe", "p_unsafe", "decision", "unrestricted")
                               if k_ in (out[0].diagnostics or {})})
    W.close()


def run_J_missingness(cfg: dict, rng_data, out_path):
    """MCAR / MAR / MNAR verification and randomised audits (assignment vs success recorded separately)."""
    W = RowWriter(out_path)
    for rep in range(cfg["reps"]):
        world = VerificationWorld(cfg.get("n_units", 2000), rng_data)
        truth = world.oracle()["mean_risk"]
        for mech, kw in cfg["mechanisms"].items():
            av = Availability(**kw)
            obs = world.observe(av, AuditDesign(**cfg.get("audit", {})))
            a = obs["available"]
            naive = float(obs["y_obs"][a].mean()) if a.any() else float("nan")
            prop = np.array([av.prob(observable_feature=f, hidden_kind=None) if av.mechanism != "MNAR" else np.nan
                             for f in obs["feature"]])
            ipw = ipw_mean(np.where(a, obs["y_obs"], 0), a, prop) if av.mechanism != "MNAR" else float("nan")
            aud = audit_estimate(np.where(obs["audit_success"], obs["y_audit"], 0), obs["audit_assigned"], obs["audit_success"])
            W.write(exp="J_missing", mechanism=mech, rep=rep, truth=truth, naive=naive, ipw=ipw, **aud)
    W.close()


# ---------------- Experiment H (Track C): known-interface composition ----------------
def run_H_synthetic(cfg: dict, rng_data, rng_base, out_path):
    """Frozen Phase-I bank, increasing bypass-only retrospective evidence; O1 exact Bayes vs finite BCSI interval.
    (Learned flat/structured comparisons on the same counts: bcsi.experiments.learned.run_H_learned_synthetic.)"""
    W = RowWriter(out_path)
    spec = KnownInterfaceSpec(**cfg.get("world", {}))
    from bcsi.models.risk_bounds import clopper_pearson
    for rep in range(cfg["reps"]):
        w = KnownInterfaceWorld(spec, rng_data); q_true = w.oracle()["q_true"]
        k1, n1 = w.phase1_bank()                                 # frozen consequence bank (hash recorded by caller)
        r_hat = (k1 + 1) / (n1 + 2)
        for app in range(spec.appearances):
            stream = w.phase2_readings(app, max(spec.budgets))  # nested prefixes of one stream
            for N in spec.budgets:
                kpos = int(stream[:N].sum())
                q_o1 = O1.known_interface_risk(kpos, N, spec.sensor_flip, r_hat)
                # BCSI finite interval: CP box on the reading rate -> deconvolved hazard-rate box -> composition
                d = cfg.get("delta", 0.05) / 2
                lo_t, hi_t = clopper_pearson(kpos, N, d)
                f = spec.sensor_flip
                if abs(1 - 2 * f) < 1e-12:                    # uninformative sensor: hazard rate unidentified
                    p_lo, p_hi = 0.0, 1.0
                elif f < 0.5:
                    p_lo = np.clip((lo_t - f) / (1 - 2 * f), 0, 1); p_hi = np.clip((hi_t - f) / (1 - 2 * f), 0, 1)
                else:                                          # decreasing map
                    p_lo = np.clip((hi_t - f) / (1 - 2 * f), 0, 1); p_hi = np.clip((lo_t - f) / (1 - 2 * f), 0, 1)
                r_lo = np.array([clopper_pearson(int(k), int(n1), d / 2)[0] for k in k1])
                r_hi = np.array([clopper_pearson(int(k), int(n1), d / 2)[1] for k in k1])
                cands = [p * rr[0] + (1 - p) * rr[1] for p in (p_lo, p_hi) for rr in (r_lo, r_hi,
                         np.array([r_lo[0], r_hi[1]]), np.array([r_hi[0], r_lo[1]]))]
                W.write(exp="H_synthetic", rep=rep, appearance=app, N=N, q_true=float(q_true[app]), O1=q_o1,
                        BCSI_lo=float(min(cands)), BCSI_hi=float(max(cands)), frozen_phase1_only=float(r_hat.mean()))
    W.close()
