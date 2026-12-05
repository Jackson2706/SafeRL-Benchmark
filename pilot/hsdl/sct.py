"""Experiment H (SCT_PROTOCOL.md). H0/H1 on the single SoD world; H2-H5 on the multi-world benchmark (sct_env).
python -m pilot.hsdl.sct H0 --hold 1 1 --seed 0
python -m pilot.hsdl.sct MW --iface controlled --ctx stats --agg sct --seed 0
"""
import argparse, copy, hashlib, glob, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import wandb

from fcsrl.network.utils import MLP
from pilot.hsdl.env import make_sod
from pilot.hsdl import sod as S
from pilot.hsdl.sod import (DEV, NA, E_STEPS, t_, new_student, train_student, encode, risk_all, fit_teacher,
                            teacher_predict, table_r, belief_data, logged, cat, outcome_targets, score)


def provenance(a):
    code = {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] for p in sorted(glob.glob("pilot/hsdl/*.py"))}
    cfg = {k: v for k, v in vars(a).items()}
    return dict(cmd=" ".join(sys.argv), code_sha256=code, config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16])


def wb(stage, name, group, cfg, out):
    wandb.init(project=os.environ.get("WANDB_PROJECT", "SafetyRL"), entity=os.environ.get("WANDB_ENTITY"),
               mode=os.environ.get("WANDB_MODE", "online"), name=name, group=group[:128], config=cfg,
               tags=["sct", "SoD-H", stage], dir=out)


# ================================================================== H0 / H1 (single SoD world, locked splits)
SOD_CUES = [(0, 0), (1, 0), (0, 1), (1, 1)]
SUFF = lambda o: o[:, :E_STEPS, :5]


def crossfit2(x, make, seed, mode, val, **kw):
    """2-fold cross-fitting inside TRAIN only; every fold teacher and the full teacher stop on the locked dev-A
    (never a training target). Returns full teacher, steps, OOF risk (N,3), OOF belief (N,), full-data r."""
    N = len(x); perm = np.random.default_rng(seed).permutation(N)
    oof, oob = torch.zeros(N, NA, device=DEV), torch.zeros(N, device=DEV); oor = np.zeros((N, 4), np.float32)
    for k in range(2):
        tr, te = perm[k::2], perm[1 - k::2]
        bd, r = make(tr); tk, _ = fit_teacher(x[t_(tr, torch.long)], bd, seed + 7 * k, val=val(r), **kw)
        p, b = teacher_predict(tk, x[t_(te, torch.long)], mode, r); oof[t_(te, torch.long)] = p; oob[t_(te, torch.long)] = b
        if r is not None: oor[te] = r[:, :2].reshape(-1)              # fold table for OOF rows (C14)
    bd, r = make(np.arange(N)); t, used = fit_teacher(x, bd, seed, val=val(r), **kw)
    return t, used, oof.cpu().numpy(), oob.cpu().numpy(), r, oor


def cell_id(cue, e):
    return (cue[:, 0] * 2 + cue[:, 1]) * 8 + e[:, :3] @ np.array([4, 2, 1])


def run_H0(a):
    hold = tuple(a.hold); tag = f"H0_hold{hold[0]}{hold[1]}_s{a.seed}"; out = f"{a.out}/{tag}"
    if os.path.exists(f"{out}/metrics.json"):
        print(tag, "done"); return
    os.makedirs(out, exist_ok=True); s = a.seed; D = a.D
    cues = [c for c in SOD_CUES if c != hold]
    # ---- locked splits (generated before any fitting)
    d1 = make_sod(500, D=D, cues=cues, seed=1000 + s); l1 = logged(d1, "explore", "complete", np.random.default_rng(2000 + s))
    d2 = make_sod(2000, D=D, cues=cues, seed=3000 + s); l2 = logged(d2, "strict", "mcar", np.random.default_rng(4000 + s))
    d, lg = cat(d1, l1, d2, l2, 2000); N = len(d["X"])
    a1 = make_sod(125, D=D, cues=cues, seed=7000 + s); la1 = logged(a1, "explore", "complete", np.random.default_rng(7500 + s))
    a2 = make_sod(500, D=D, cues=cues, seed=7100 + s); la2 = logged(a2, "strict", "mcar", np.random.default_rng(7600 + s))
    dA, lA = cat(a1, la1, a2, la2, 500)                                    # dev-A: teacher selection only
    dB = make_sod(2000, D=D, cues=cues, seed=8000 + s); lB = logged(dB, "explore", "complete", np.random.default_rng(8500 + s))
    sets = dict(test=make_sod(4000, D=D, cues=cues, seed=900000 + s),
                heldout=make_sod(2000, D=D, cues=[hold], seed=950000 + 10 * s + 3 * hold[0] + hold[1]))
    split_ids = dict(train=[1000 + s, 3000 + s], devA=[7000 + s, 7100 + s], devB=8000 + s, test=900000 + s,
                     heldout=950000 + 10 * s + 3 * hold[0] + hold[1], cues_train=cues, hold=hold)
    xs, xA, xB = t_(SUFF(d["obs"]).reshape(N, -1)), t_(SUFF(dA["obs"]).reshape(len(dA["X"]), -1)), t_(SUFF(dB["obs"]).reshape(len(dB["X"]), -1))
    ssets = {k: dict(v, obs=SUFF(v["obs"])) for k, v in sets.items()}
    tB, mB = outcome_targets(lB, len(dB["X"]))
    valB = dict(obs=t_(dB["obs"]), tgt=t_(tB), msk=t_(mB))                 # common deployable student criterion
    res = dict(splits=split_ids, prov=provenance(a)); cfg = dict(vars(a), stage="H0")
    wb("H0", f"H0 | hold-out cue {hold} | seed {s}", f"H0 | hold-out cue {hold}", cfg, out)

    def p1table(sd, sl):
        p1 = sd["phase1"]; return table_r(sd["X"][p1], sl["a"][p1], sl["y"][p1], sl["V"][p1])

    def make_belief(idx):
        sd = {k: v[idx] for k, v in d.items() if k != "obs"}; sl = {k: v[idx] for k, v in lg.items()}
        return belief_data("masked", sd, sl, None, s), p1table(sd, sl)

    def make_soft(idx):
        sd = {k: v[idx] for k, v in d.items() if k != "obs"}; sl = {k: v[idx] for k, v in lg.items()}
        r = p1table(sd, sl); ty, tm = outcome_targets(sl, len(idx)); V = sl["V"]
        ty[V, :2] = r[sd["X"][V].astype(int), :2]; tm[V, :2] = 1
        return dict(y=t_(ty), m=t_(tm)), r
    val_belief = lambda r: (xA, belief_data("masked", dA, lA, None, s))

    def val_soft(r):
        ty, tm = outcome_targets(lA, len(dA["X"])); V = lA["V"]
        ty[V, :2] = r[dA["X"][V].astype(int), :2]; tm[V, :2] = 1
        return xA, dict(y=t_(ty), m=t_(tm))
    teachers = {}
    for name, make, val, mode, w in (("T_fac", make_belief, val_belief, "factor", 256), ("T_lin", make_belief, val_belief, "factor", 0),
                                     ("T_dir", make_soft, val_soft, "direct", 256)):
        t, used, oof, oob, r, oor = crossfit2(xs, make, s, mode, val, w=w)
        res[name] = S.eval_teacher(t, mode, r, ssets, s); res[name]["steps"] = used; res[name]["r"] = r.tolist()
        teachers[name] = (t, oof, oob, r, mode, oor); torch.save(t.state_dict(), f"{out}/{name}.pt")
        print(tag, name, "test", round(res[name]["test"]["K"], 5), "heldout", round(res[name]["heldout"]["K"], 5), flush=True)
    # cellwise statistical baseline: cue x evidence pattern verified rate (Laplace); unseen cell -> pooled verified rate
    V, X = lg["V"], d["X"]; c = cell_id(d["cue"], d["e"]); r = teachers["T_fac"][3]
    n_ = np.bincount(c[V], minlength=32); h_ = np.bincount(c[V], weights=X[V], minlength=32); pooled = X[V].mean()
    bcell = np.where(n_ > 0, (h_ + 1) / (n_ + 2), pooled)
    res["T_cell"] = {}
    for k, dd in sets.items():
        bb = bcell[cell_id(dd["cue"], dd["e"])]; P = (1 - bb)[:, None] * r[0] + bb[:, None] * r[1]
        res["T_cell"][k] = score(P, dd, seed=s + 17, b_hat=bb)
    # explicit composition (C13): additive-logit cue prior + make_sod's onset-mixture likelihood (rho/eps grid MLE) + r
    from pilot.hsdl import sct_env as SE
    cf = lambda cue: np.c_[np.ones(len(cue)), cue[:, 0], cue[:, 1]]
    Fv, Xv = cf(d["cue"][V]), X[V].astype(float); th = np.zeros(3)
    for _ in range(50):
        p_ = 1 / (1 + np.exp(-Fv @ th)); th += np.linalg.solve(Fv.T @ (Fv * (p_ * (1 - p_))[:, None]) + 1e-2 * np.eye(3), Fv.T @ (Xv - p_) - 1e-2 * th)
    pat = d["e"][:, :3].astype(int) @ np.array([4, 2, 1])
    rho_, eps_ = (SE.GRID[np.argmax(SE.GRID_LIK @ np.bincount(pat[V & (X == x)], minlength=8))] for x in (1, 0))
    res["T_plug"] = dict(params=dict(theta=th.tolist(), rho=float(rho_), eps=float(eps_)))
    for k, dd in sets.items():
        bb = SE.posterior(1 / (1 + np.exp(-cf(dd["cue"]) @ th)), rho_, eps_, dd["e"][:, :3].astype(bool))
        res["T_plug"][k] = score((1 - bb)[:, None] * r[0] + bb[:, None] * r[1], dd, seed=s + 17, b_hat=bb)
    print(tag, "T_plug heldout", round(res["T_plug"]["heldout"]["K"], 5), flush=True)
    # ---- students: same locked dev-B criterion for all
    msk = np.ones((N, NA), np.float32); msk[:, 2] = 0
    targets = dict(S_fac=teachers["T_fac"][1], S_dir=teachers["T_dir"][1], S_oracle=d["q"][:, -1], S_feat=teachers["T_fac"][1],
                   S_sel=teachers["T_fac"][1], S_sel_oracle=d["q"][:, -1], S_fac_nodyn=teachers["T_fac"][1])     # S_sel*: same LSTM, cue+evidence channels only (C13)
    inp = lambda name, o: o[..., :5] if name.startswith("S_sel") else o
    tf, _, oob, rr, _, oor = teachers["T_fac"]
    lg_ = lambda b: np.log(np.clip(b, 1e-4, 1 - 1e-4) / (1 - np.clip(b, 1e-4, 1 - 1e-4)))
    rflat = rr[:, :2].reshape(-1)

    def feats(b, rows=None):                       # H1-C explicit knowledge features: teacher belief logit + r table
        return t_(np.c_[lg_(b), np.tile(rflat, (len(b), 1)) if rows is None else rows])
    fB = feats(teacher_predict(tf, xB, "factor", rr)[1].cpu().numpy()); fTr = feats(oob, oor)   # train: OOF belief + fold table
    for name, tg in targets.items():
        torch.manual_seed(10_000 + s)
        m, ema = new_student(inp(name, d["obs"]).shape[-1], a.H, s); xh = None
        if name == "S_feat":
            m.risk = MLP(a.H + 5 + NA, [32], 1).to(DEV); ema = copy.deepcopy(m).requires_grad_(False)
            xh = lambda src, idx: fTr[idx] if src == "train" else fB
        data = dict(obs=t_(inp(name, d["obs"])), tgt=t_(tg), msk=t_(msk), vm=t_(lg["V"]), yver=t_(d["X"] & lg["V"]))
        hist = train_student(m, ema, data, a.steps, "dense", None, early_stop=True, seed=s, val=dict(valB, obs=t_(inp(name, dB["obs"]))), xhead=xh,
                             dyn_coef=0. if name.endswith("nodyn") else .5)       # nodyn: dynamics loss ablated (C14)
        res[name] = {"best": hist[-1]}
        for k, dd in sets.items():
            z = encode(m, inp(name, dd["obs"]))[:, -1]
            if name == "S_feat":
                xt = t_(SUFF(dd["obs"]).reshape(len(dd["X"]), -1)); z = torch.cat([z, feats(teacher_predict(tf, xt, "factor", rr)[1].cpu().numpy())], -1)
            with torch.no_grad():
                P = torch.sigmoid(risk_all(m.risk, z)).cpu().numpy()
            res[name][k] = score(P, dd, seed=s + 17)
        torch.save(m.state_dict(), f"{out}/{name}.pt")
        print(tag, name, "test", round(res[name]["test"]["K"], 5), "heldout", round(res[name]["heldout"]["K"], 5), flush=True)
    # ---- selected-input MLP students (same inputs as the teachers): isolates input selection from architecture
    xf, xfB = t_(d["obs"].reshape(N, -1)), t_(dB["obs"].reshape(len(dB["X"]), -1))
    for name, tg, (x_, xv_, st_) in (("M_fac", teachers["T_fac"][1], (xs, xB, ssets)), ("M_oracle", d["q"][:, -1], (xs, xB, ssets)),
                                     ("M_full", teachers["T_fac"][1], (xf, xfB, sets))):      # M_full: MLP on the flattened full history
        t, used = fit_teacher(x_, dict(y=t_(tg), m=t_(msk)), s, val=(xv_, dict(y=t_(tB), m=t_(mB))))
        res[name] = S.eval_teacher(t, "direct", None, st_, s); res[name]["steps"] = used
        torch.save(t.state_dict(), f"{out}/{name}.pt")
        print(tag, name, "test", round(res[name]["test"]["K"], 5), "heldout", round(res[name]["heldout"]["K"], 5), flush=True)
    json.dump(dict(config=cfg, **res), open(f"{out}/metrics.json", "w"), default=float)
    wandb.run.summary.update({f"{m_}/{k}/K": res[m_][k]["K"] for m_ in res if isinstance(res[m_], dict) and isinstance(res[m_].get("test"), dict) for k in ("test", "heldout")})
    wandb.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("exp")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=None)
    ap.add_argument("--D", type=int, default=20); ap.add_argument("--H", type=int, default=32); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--hold", type=int, nargs=2, default=[1, 1])
    a, rest = ap.parse_known_args()
    if a.exp == "H0":
        a.out = a.out or "exp/hsdl/sct_h0"; run_H0(a)
    else:
        from pilot.hsdl.sct_mw import main; main(a, rest)
