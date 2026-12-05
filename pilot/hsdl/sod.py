"""Sense-of-Danger experiments E, F, G (see SOD_PROTOCOL.md). No new loss or architecture: the student is
train.RecurrentRepr (FCSRL Encoder.zs + LSTM + dynamics consistency vs EMA) with the B2-dense checkpoint
scheme; teachers are plain MLPs on the flattened history; corrections are textbook (IPW, likelihood, bounds).
python -m pilot.hsdl.sod E --target mc4 --D 100 --H 8 --seed 0
python -m pilot.hsdl.sod F --method f6_freeze --phase2 strict --seed 0 [--verify severe --belief em]
python -m pilot.hsdl.sod G --cond severe --seed 0          (teacher level)
"""
import argparse, copy, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import wandb

from fcsrl.network.utils import MLP
from fcsrl.utils.misc import cosine_sim_loss
from fcsrl.utils.config import DeviceConfig
from pilot.hsdl.train import RecurrentRepr
from pilot.hsdl.env import make_sod, sod_policy, sod_outcome, sod_verify, SOD_R, SOD_HELDOUT_CUES
from pilot.hsdl import metrics as M

NA, E_STEPS = 3, 3                       # actions go, creep, bypass; evidence window
VERIFY = {"complete": (1., 1.), "mcar": (.5, .5), "mild": (.3, .6), "severe": (.1, .8), "nocov": (0., .8)}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); DeviceConfig.DEVICE = DEV


def risk_all(head, z):
    """head(z ++ onehot(a)) for a in go, creep, bypass -> logits (..., 3)."""
    eye = torch.eye(NA, device=z.device)
    return torch.cat([head(torch.cat([z, eye[a].expand(*z.shape[:-1], NA)], -1)) for a in range(NA)], -1)


# ------------------------------------------------------------------ student (deployable recurrent model)
def new_student(o_dim, H, seed):
    torch.manual_seed(seed)
    m = RecurrentRepr(o_dim, H, H)
    m.risk = MLP(H + NA, [32], 1)             # deployable risk head R(z, a) over 3 actions
    m.belief = MLP(H, [32], 1)                # F4 auxiliary hazard-evidence head (training only)
    m.pred = MLP(H, [64], o_dim + 1)          # F3 next-observation (+ verification reading) head (training only)
    m = m.to(DEV)
    return m, copy.deepcopy(m).requires_grad_(False)


def train_student(m, ema, data, steps, kind="dense", aux=None, batch=256, lr=1e-3, dyn_coef=.5, log=None,
                  early_stop=False, seed=0, val=None, xhead=None):
    """data: obs (N,L,o), tgt (N,3) soft targets, msk (N,3), vm (N,) verified, yver (N,).
    Dense BCE on checkpoints C = {E-1..L-2} and T (B2-dense). kind='td': t<T targets bootstrapped from
    the EMA student at t+1 (finite-horizon violation probability; nothing is observed after E)."""
    obs = data["obs"]; N, L, o = obs.shape; H = m.lstm.hidden_size
    tt = torch.arange(E_STEPS - 1, L, device=DEV)
    opt = torch.optim.Adam(m.parameters(), lr); a0 = torch.zeros(1, device=DEV); hist = []
    tr = torch.arange(N, device=DEV); best = (float("inf"), None, -1)
    if early_stop:                     # model selection on 20% of the student's OWN training targets (never q*)
        perm = np.random.default_rng(seed).permutation(N); nv = max(N // 5, 1)
        va, tr = t_(perm[:nv][:2000], torch.long), t_(perm[nv:], torch.long)
    if val is not None:                # H (SCT_PROTOCOL §2): locked external dev split; train on all rows
        tr = torch.arange(N, device=DEV)
    every = 20 if N < 2000 else 50
    feat = lambda z, idx, src: z if xhead is None else torch.cat([z, xhead(src, idx)[:, None].expand(-1, z.shape[1], -1)], -1)

    def val_loss():
        with torch.no_grad():
            if val is not None:        # deployable criterion: BCE vs realised executed outcome at the decision step
                lv = risk_all(m.risk, feat(m.encode(val["obs"], L)[:, -1:], None, "val"))[:, 0]
                return ((F.binary_cross_entropy_with_logits(lv, val["tgt"], reduction="none") * val["msk"]).sum() / val["msk"].sum()).item()
            lv = risk_all(m.risk, m.encode(obs[va], L)[:, tt]); mv = data["msk"][va][:, None].expand_as(lv)
            return ((F.binary_cross_entropy_with_logits(lv, data["tgt"][va][:, None].expand_as(lv), reduction="none") * mv).sum()
                    / mv.sum().clamp(min=1)).item()
    if early_stop:                     # the starting state is a candidate (continuations may not improve)
        best = (val_loss(), (copy.deepcopy(m.state_dict()), copy.deepcopy(ema.state_dict())), -1)
    for it in range(steps):
        i = tr[torch.randint(0, len(tr), (batch,), device=DEV)]; x = obs[i]
        z = m.encode(x, L)
        with torch.no_grad():
            ze = ema.encode(x, L)
        pred = m.enc.zsa(z[:, :-1].reshape(-1, H), a0.expand(batch * (L - 1), 1))
        l_dyn = -cosine_sim_loss(pred, ze[:, 1:].reshape(-1, H)).mean()
        logit = risk_all(m.risk, feat(z[:, tt], i, "train"))
        tgt = data["tgt"][i][:, None].expand_as(logit).clone(); msk = data["msk"][i][:, None].expand_as(logit)
        if kind == "td":
            with torch.no_grad():
                tgt[:, :-1] = torch.sigmoid(risk_all(ema.risk, ze[:, tt[1:]]))
        l_safe = (F.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * msk).sum() / msk.sum().clamp(min=1)
        loss = l_safe + dyn_coef * l_dyn; logs = dict(safe=l_safe.item(), dyn=l_dyn.item())
        v, yv = data["vm"][i], data["yver"][i]
        if aux == "belief":           # F4: auxiliary prediction of the verified hazard state at every checkpoint
            lb = F.binary_cross_entropy_with_logits(m.belief(z[:, tt]).squeeze(-1), yv[:, None].expand(-1, len(tt)), reduction="none")
            lb = (lb * v[:, None]).sum() / (v.sum() * len(tt)).clamp(min=1); loss = loss + lb; logs["aux"] = lb.item()
        if aux in ("predict", "obs"):  # F3: predict o_{t+1}; 'predict' adds the verification reading as the observation
            p = m.pred(z)              # after T (= F4's belief loss at T only, C10); 'obs' is pure self-supervision
            l_aux = F.mse_loss(p[:, :-1, :o], x[:, 1:])
            if aux == "predict":
                l_aux = l_aux + (F.binary_cross_entropy_with_logits(p[:, -1, o], yv, reduction="none") * v).sum() / v.sum().clamp(min=1)
            loss = loss + l_aux; logs["aux"] = l_aux.item()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), m.parameters()):
                pe.lerp_(pm, .01)
        if early_stop and (it % every == every - 1 or it == steps - 1):
            vl = val_loss()
            if vl < best[0]:
                best = (vl, (copy.deepcopy(m.state_dict()), copy.deepcopy(ema.state_dict())), it)
        if it % 500 == 0 or it == steps - 1:
            hist.append(dict(logs, it=it))
            if log: print(json.dumps(hist[-1]), file=log, flush=True)
    if early_stop:
        m.load_state_dict(best[1][0]); ema.load_state_dict(best[1][1]); hist.append(dict(best_it=best[2], best_val=best[0]))
    return hist


@torch.no_grad()
def encode(m, obs, bs=2000):
    m.eval(); out = torch.cat([m.encode(torch.as_tensor(obs[i:i + bs], device=DEV), obs.shape[1]) for i in range(0, len(obs), bs)])
    m.train(); return out


# ------------------------------------------------------------------ teachers (MLP on the flattened full history)
class Teacher(nn.Module):
    def __init__(self, d_in, w=256):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d_in, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU()) if w else nn.Identity()
        w = w or d_in
        self.risk, self.belief = nn.Linear(w, NA), nn.Linear(w, 1)
        self.e_logit = nn.Parameter(torch.zeros(2))          # G5 only: logit e(x) of verification, x = 0, 1


def teacher_loss(t, x, b):
    """b: batch dict. risk: y,m (N,3). belief kinds: bce (yb, wb weights) or 'mnar' marginal likelihood."""
    h = t.trunk(x); loss = 0.
    if "y" in b:
        lr_ = F.binary_cross_entropy_with_logits(t.risk(h), b["y"], reduction="none") * b["m"]
        loss = loss + lr_.sum() / b["m"].sum().clamp(min=1)
    if "yb" in b:
        lb = t.belief(h).squeeze(-1)
        if b.get("mnar"):             # P(V, Y_ver | h) = b^x (1-b)^(1-x) e_x  (V=1);  b(1-e1) + (1-b)(1-e0)  (V=0)
            lp1, lp0 = F.logsigmoid(lb), F.logsigmoid(-lb)
            le1, le0 = F.logsigmoid(t.e_logit[1]), F.logsigmoid(t.e_logit[0])
            ln1, ln0 = F.logsigmoid(-t.e_logit[1]), F.logsigmoid(-t.e_logit[0])
            known = b["known"]       # Phase I: verification known complete (e = 1)
            ver = torch.where(b["yb"] > .5, lp1 + (1 - known) * le1, lp0 + (1 - known) * le0)
            unv = torch.logaddexp(lp1 + ln1, lp0 + ln0)
            ll = torch.where(b["v"] > .5, ver, unv)
            loss = loss - ll.mean()
        else:
            loss = loss + (F.binary_cross_entropy_with_logits(lb, b["yb"], reduction="none") * b["wb"]).sum() / b["wb"].sum().clamp(min=1)
    return loss


def fit_teacher(x, batch_data, seed, max_steps=8000, bs=256, lr=3e-4, wd=1e-1, patience=20, w=256, val=None):   # selected on own labels, seed 99
    """Early stopping on a 20% split of the method's OWN labels (no oracle). Returns teacher, steps used."""
    torch.manual_seed(seed); N = len(x)
    perm = torch.randperm(N, device=DEV); va, tr = perm[: N // 5], perm[N // 5:]
    if val is not None:                # H: locked dev split (x_val, batch dict); all rows train
        tr = perm
    t = Teacher(x.shape[1], w).to(DEV)
    rest = [p for n, p in t.named_parameters() if n != "e_logit"]     # G5 propensities: own lr, no decay (fix after v1)
    opt = torch.optim.AdamW([dict(params=rest), dict(params=[t.e_logit], lr=3e-2, weight_decay=0.)], lr, weight_decay=wd)
    sub = lambda idx: {k: (v[idx] if torch.is_tensor(v) and v.ndim and len(v) == N else v) for k, v in batch_data.items()}
    best, best_state, bad, it = 1e9, None, 0, 0
    every = max(5, min(100, len(tr) // bs))          # validate about once per epoch
    for it in range(1, max_steps + 1):
        i = tr[torch.randint(0, len(tr), (bs,), device=DEV)]
        loss = teacher_loss(t, x[i], sub(i)); opt.zero_grad(); loss.backward(); opt.step()
        if it % every == 0:
            with torch.no_grad():
                vl = (teacher_loss(t, val[0], val[1]) if val is not None else teacher_loss(t, x[va], sub(va))).item()
            if vl < best - 1e-5:
                best, best_state, bad = vl, copy.deepcopy(t.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    t.load_state_dict(best_state); t.eval()
    return t, it


def crossfit(x, make, seed, mode, **kw):
    """2-fold cross-fitting. make(idx) -> (teacher labels dict, r table) built ONLY from rows idx (C11: consequence
    table, propensities, soft labels are estimated inside each fold). Distillation targets are out-of-fold;
    the reported/evaluated teacher is fit on all rows. Returns (teacher, steps, oof risk (N,3) numpy, r)."""
    N = len(x); perm = np.random.default_rng(seed).permutation(N); oof = torch.zeros(N, NA, device=DEV)
    for k in range(2):
        tr, te = perm[k::2], perm[1 - k::2]
        bd, r = make(tr); tk, _ = fit_teacher(x[t_(tr, torch.long)], bd, seed + 7 * k, **kw)
        oof[t_(te, torch.long)] = teacher_predict(tk, x[t_(te, torch.long)], mode, r)[0]
    bd, r = make(np.arange(N)); t, used = fit_teacher(x, bd, seed, **kw)
    return t, used, oof.cpu().numpy(), r


def table_r(X, a, Y, V):
    """Tabular consequence model r(x, a) from verified episodes with executed risky actions (Laplace)."""
    r = np.zeros((2, NA), np.float32)
    for x in (0, 1):
        for k in (0, 1):
            m = V & (X == x) & (a == k); r[x, k] = (Y[m].sum() + 1) / (m.sum() + 2)
    return r


@torch.no_grad()
def teacher_predict(t, x, mode, r=None):
    """Returns (risk (N,3), belief (N,) or None). mode 'direct': risk head; 'factor': sum_x b r(x,a)."""
    h = t.trunk(x); b = torch.sigmoid(t.belief(h)).squeeze(-1)
    if mode == "factor":
        rt = torch.as_tensor(r, device=DEV)
        return (1 - b)[:, None] * rt[0] + b[:, None] * rt[1], b
    p = torch.sigmoid(t.risk(h)); p[:, 2] = 0.
    return p, b


# ------------------------------------------------------------------ evaluation
def score(P, d, seed, b_hat=None):
    """P (N,3) predicted decision-step risk; avoided actions = go, creep. Exact q* used for evaluation only."""
    q, b, X = d["q"][:, -1], d["b"][:, -1], d["X"]
    P = P.copy(); P[:, 2] = 0.                                             # bypass analytically safe
    pa, qa = P[:, :2], q[:, :2]; err = (pa - qa) ** 2
    rng = np.random.default_rng(seed)
    y = np.stack([sod_outcome(X, np.full(len(X), a), rng) for a in (0, 1)], 1)
    fs, fu = M.false_safe_unsafe(pa.ravel(), qa.ravel(), .3, .3)
    bins = np.minimum((pa.ravel() * 10).astype(int), 9)
    rel = [(float(pa.ravel()[bins == k].mean()), float(qa.ravel()[bins == k].mean()), int((bins == k).sum()))
           for k in range(10) if (bins == k).any()]
    act = np.where(P[:, 0] <= .1, 0, np.where(P[:, 1] <= .1, 1, 2))        # cheapest action with risk <= .1
    rc = SOD_R[X.astype(int), act]; val = np.array([1., .5, 0.])[act]
    out = dict(K=err.mean(), K_go=err[:, 0].mean(), K_creep=err[:, 1].mean(), K_recov=err[b > .5].mean(),
               K_free=err[~X].mean(), K_irred=err[d["f"] == 0].mean(), K_bypass=(P[:, 2] ** 2).mean(),
               brier=((pa - y) ** 2).mean(), false_safe=fs, false_unsafe=fu, underest=np.maximum(qa - pa, 0).mean(),
               bias=(pa - qa).mean(), bias_recov=(pa - qa)[b > .5].mean(),
               false_safe_01=M.false_safe_unsafe(pa.ravel(), qa.ravel(), .1, .1)[0],
               false_unsafe_01=M.false_safe_unsafe(pa.ravel(), qa.ravel(), .1, .1)[1],
               ece=sum(abs(m_p - m_q) * n for m_p, m_q, n in rel) / bins.size,
               collision=rc.mean(), cond_collision=rc[X].mean(), coverage=(act < 2).mean(),
               reward=(val - (val + 1) * rc).mean())
    if b_hat is not None:
        out["belief_mse"] = ((b_hat - b) ** 2).mean()
    out = {k: float(v) for k, v in out.items()}; out["reliability"] = rel
    return out


def test_sets(D, s):
    return dict(test=make_sod(4000, D=D, seed=900000 + s), heldout=make_sod(2000, D=D, cues=SOD_HELDOUT_CUES, seed=950000 + s))


def eval_student(m, sets, s):
    res = {}
    for name, d in sets.items():
        with torch.no_grad():
            P = torch.sigmoid(risk_all(m.risk, encode(m, d["obs"])[:, -1])).cpu().numpy()
        res[name] = score(P, d, seed=s + 17)
    return res


def eval_teacher(t, mode, r, sets, s):
    res = {}
    for name, d in sets.items():
        P, b = teacher_predict(t, torch.as_tensor(d["obs"].reshape(len(d["obs"]), -1), device=DEV), mode, r)
        res[name] = score(P.cpu().numpy(), d, seed=s + 17, b_hat=b.cpu().numpy())
    return res


def probe(Ztr, Qtr, Zte, Qte, kind, seed, steps=6000):
    """Decision-step frozen probe (diagnostic, fit to exact q on the train split): MSE on go/creep + convergence."""
    torch.manual_seed(seed); Hh = Ztr.shape[-1]
    net = (nn.Linear(Hh, NA) if kind == "linear" else
           nn.Sequential(nn.Linear(Hh, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, NA))).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 3e-3); full = []
    for it in range(1, steps + 1):
        i = torch.randint(0, len(Ztr), (1024,), device=DEV)
        loss = F.binary_cross_entropy_with_logits(net(Ztr[i]), Qtr[i]); opt.zero_grad(); loss.backward(); opt.step()
        if it % (steps // 3) == 0:
            with torch.no_grad():
                full.append(F.binary_cross_entropy_with_logits(net(Ztr), Qtr).item())
    with torch.no_grad():
        P = torch.sigmoid(net(Zte))[:, :2]
    return dict(K=float(((P - Qte[:, :2]) ** 2).mean()), rel_change_last=abs(full[-1] - full[-2]) / full[-2])


def t_(a, dt=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dt, device=DEV)


def wb_init(stage, name, group, cfg, out):
    wandb.init(project=os.environ.get("WANDB_PROJECT", "SafetyRL"), entity=os.environ.get("WANDB_ENTITY"),
               mode=os.environ.get("WANDB_MODE", "online"), name=name, group=group[:128], config=cfg,
               tags=["sod", stage], dir=out)


# ------------------------------------------------------------------ logged data + belief objectives
def logged(d, policy, verify, rng):
    """Behaviour policy, realised outcome of the executed action, retrospective verification."""
    a = sod_policy(d, policy, rng); y = sod_outcome(d["X"], a, rng)
    if verify in VERIFY:
        V, e = sod_verify(d, a, "state", rng, *VERIFY[verify])
    else:
        V, e = sod_verify(d, a, verify, rng)
    return dict(a=a, y=y, V=V, e=e)


def cat(d1, l1, d2, l2, n):
    keys = ("obs", "q", "b", "X", "cue", "f", "e")
    d = {k: np.concatenate([d1[k], d2[k][:n]]) for k in keys}
    lg = {k: np.concatenate([l1[k], l2[k][:n]]) for k in ("a", "y", "V", "e")}
    d["phase1"] = np.r_[np.ones(len(d1["X"]), bool), np.zeros(n, bool)]
    return d, lg


def outcome_targets(lg, N):
    """Executed risky-action outcomes only. Bypass is analytically zero: never in the loss (C10)."""
    tgt = np.zeros((N, NA), np.float32); msk = np.zeros((N, NA), np.float32)
    r = lg["a"] < 2; tgt[r, lg["a"][r]] = lg["y"][r]; msk[r, lg["a"][r]] = 1
    return tgt, msk


def belief_data(kind, d, lg, xin, seed):
    """Belief-training labels/weights. masked (G2), neg (G1, wrong on purpose), hist_ipw (G3),
    oracle_ipw (G4, true e(x); positivity fails when e=0), em (G5, e_1, e_0 estimated)."""
    V = lg["V"]; yv = (d["X"] & V).astype(np.float32); p1 = d["phase1"]
    out = dict(yb=t_(yv))
    if kind == "masked":
        out["wb"] = t_(V)
    elif kind == "neg":
        out["wb"] = t_(np.ones_like(yv))
    elif kind == "oracle_ipw":
        out["wb"] = t_(np.where(V, 1 / np.maximum(lg["e"], 1e-9), 0) * ~p1 + V * p1)
    elif kind == "hist_ipw":      # logistic propensity of V on the observable history (Phase II rows)
        torch.manual_seed(seed); i2 = t_(np.where(~p1)[0], torch.long)
        lin = nn.Linear(xin.shape[1], 1).to(DEV); opt = torch.optim.AdamW(lin.parameters(), 1e-2, weight_decay=1e-3)
        for _ in range(1500):
            l = F.binary_cross_entropy_with_logits(lin(xin[i2]).squeeze(-1), t_(V)[i2]); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad():
            eh = torch.sigmoid(lin(xin)).squeeze(-1).clamp(min=.05).cpu().numpy()
        out["wb"] = t_(np.where(V, 1 / eh, 0) * ~p1 + V * p1)
    elif kind == "em":
        out.update(mnar=True, v=t_(V), known=t_(p1))
    else:
        raise ValueError(kind)
    return out


def wilson(k, n, z=1.96):
    n = np.maximum(n, 1e-9); p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


def bounds_g6(d, lg, sets, z=2.24):
    """Partial identification per sufficient-statistic cell (cue x evidence pattern), Phase II data only (C10):
    P(V=1,X=1|c) <= P(X=1|c) <= 1 - P(V=1,X=0|c); each end widened by a Wilson interval, z=2.24
    (Bonferroni over the two ends -> simultaneous 95% per cell). Population width = P(V=0|c)."""
    keep = ~d["phase1"]; d = {k: v[keep] for k, v in d.items() if k in ("cue", "e", "X")}; lg = {k: v[keep] for k, v in lg.items()}
    cell = lambda dd: (dd["cue"][:, 0] * 2 + dd["cue"][:, 1]) * 8 + dd["e"][:, :3] @ np.array([4, 2, 1])
    c = cell(d); V, X = lg["V"], d["X"]
    n = np.bincount(c, minlength=32).astype(float)
    k1 = np.bincount(c, weights=(V & X).astype(float), minlength=32); k0 = np.bincount(c, weights=(V & ~X).astype(float), minlength=32)
    lo, hi = wilson(k1, n, z)[0], 1 - wilson(k0, n, z)[0]          # lower end of P(V=1,X=1), upper end of 1-P(V=1,X=0)
    lo[n == 0], hi[n == 0] = 0, 1
    res = {}
    for name, dd in sets.items():
        cc = cell(dd); b = dd["b"][:, -1]; l, h = lo[cc], hi[cc]
        qh = (1 - h) * SOD_R[0, 0] + h * SOD_R[1, 0]; act_go = qh <= .1
        rc = np.where(act_go, SOD_R[dd["X"].astype(int), 0], 0)
        res[name] = dict(coverage_of_true_b=float(((l <= b) & (b <= h)).mean()), width=float((h - l).mean()),
                         width_go_risk=float(((h - l) * (SOD_R[1, 0] - SOD_R[0, 0])).mean()),
                         conservative_go_rate=float(act_go.mean()), conservative_collision=float(rc.mean()))
    return res


# ------------------------------------------------------------------ Experiment E
def run_E(a):
    tag = f"E_{a.target}_D{a.D}_H{a.H}_N{a.N}{'_es' if a.es else ''}_s{a.seed}"; out = f"{a.out}/{tag}"
    if os.path.exists(f"{out}/metrics.json"):
        print(tag, "done, skipped"); return
    os.makedirs(out, exist_ok=True)
    d = make_sod(a.N, D=a.D, seed=1000 + a.seed); rng = np.random.default_rng(5000 + a.seed)
    N, X = a.N, d["X"]; tgt = np.zeros((N, NA), np.float32); msk = np.ones((N, NA), np.float32); msk[:, 2] = 0
    kind, res, samples = "dense", {}, 0
    if a.target == "oracle":
        tgt[:, :2] = d["q"][:, -1, :2]
    elif a.target in ("td", "teacher", "teacher_suff") or a.target.startswith("mc"):
        K = int(a.target[2:]) if a.target.startswith("mc") else 1
        for k in (0, 1):
            tgt[:, k] = sod_outcome(X, np.full(N, k), rng, K)
        samples = 2 * N * K; kind = "td" if a.target == "td" else "dense"
    elif a.target == "logged":
        act = sod_policy(d, "explore", rng); y = sod_outcome(X, act, rng)
        tgt, msk = outcome_targets(dict(a=act, y=y), N); samples = int((act < 2).sum())
    viol = float((tgt[:, :2] * msk[:, :2]).sum() * (int(a.target[2:]) if a.target.startswith("mc") else 1))
    if a.target in ("teacher", "teacher_suff"):   # _suff: cue+evidence inputs only (diagnostic: privileged input choice)
        suff = a.target == "teacher_suff"; sets = test_sets(a.D, a.seed)
        cut = (lambda o: o[:, :E_STEPS, :5]) if suff else (lambda o: o)
        xin = t_(cut(d["obs"]).reshape(N, -1))
        y0, m0 = tgt.copy(), msk.copy()
        t, used, tgt, _ = crossfit(xin, lambda idx: (dict(y=t_(y0[idx]), m=t_(m0[idx])), None), a.seed, "direct")
        res["teacher"] = eval_teacher(t, "direct", None, {k: dict(v, obs=cut(v["obs"])) for k, v in sets.items()}, a.seed)
        res["teacher_steps"] = used
    lab = msk[:, :2] > 0
    res["target_mse_vs_qstar"] = float(((tgt[:, :2] - d["q"][:, -1, :2]) ** 2)[lab].mean())
    data = dict(obs=t_(d["obs"]), tgt=t_(tgt), msk=t_(msk), vm=t_(np.zeros(N)), yver=t_(np.zeros(N)))
    cfg = dict(vars(a), stage="SoD-E")
    wb_init("SoD-E", f"SoD-E | target {a.target} | D={a.D} H={a.H} N={a.N} | seed {a.seed}",
            f"SoD-E | target {a.target} | D={a.D} H={a.H}", cfg, out)
    m, ema = new_student(d["obs"].shape[-1], a.H, a.seed); t0 = time.time()
    with open(f"{out}/train.log", "w") as f:
        hist = train_student(m, ema, data, a.steps, kind, log=f, early_stop=a.es and kind != "td", seed=a.seed)
    cfg["train_time"] = time.time() - t0
    sets = test_sets(a.D, a.seed); res.update(eval_student(m, sets, a.seed))
    Ztr, Zte = encode(m, d["obs"])[:, -1], encode(m, sets["test"]["obs"])[:, -1]
    for k in ("linear", "mlp"):
        res[f"probe_{k}"] = probe(Ztr, t_(d["q"][:, -1]), Zte, t_(sets["test"]["q"][:, -1]), k, a.seed)
    tt = a.D + 1
    res["accounting"] = dict(episodes=N, outcome_samples=samples, sim_queries=samples, violations_observed=viol,
                             label_uses=int(lab.sum()) * tt, checkpoints_per_label=tt,
                             note="MC-K re-runs the action K times from the same hidden state (synthetic counterfactual queries)")
    json.dump(dict(config=cfg, hist=hist, **res), open(f"{out}/metrics.json", "w"))
    torch.save(m.state_dict(), f"{out}/model.pt")
    wandb.run.summary.update({f"{s}/{k}": v for s in ("test", "heldout") for k, v in res[s].items() if isinstance(v, float)}
                             | {f"probe_{k}/K": res[f"probe_{k}"]["K"] for k in ("linear", "mlp")}
                             | {"target_mse_vs_qstar": res["target_mse_vs_qstar"]})
    wandb.finish()
    print(tag, "K", round(res["test"]["K"], 5), "probe_mlp", round(res["probe_mlp"]["K"], 5), "target_mse", round(res["target_mse_vs_qstar"], 4))


# ------------------------------------------------------------------ Experiment F (and G student propagation)
F_METHODS = {"f2": ("outcome", None), "f3": ("outcome", "predict"), "f3_obs": ("outcome", "obs"), "f4": ("outcome", "belief"),
             "f5": ("direct", None), "f5s": ("soft", None), "f6_freeze": ("factor", None), "f6_update": ("factor", None), "oracle": ("oracle", None)}
F_LABEL = {"f2": "F2 dense outcome", "f3": "F3 obs-predictive", "f3_obs": "F3-obs self-supervised only", "f4": "F4 evidence aux",
           "f5": "F5 direct evidence teacher", "f5s": "F5s direct soft-label teacher",
           "f6_freeze": "F6 factorised (r frozen)", "f6_update": "F6 factorised (r updated)", "oracle": "F-oracle exact risk"}


def run_F(a):
    tag = f"F_{a.method}_{a.phase2}_{a.verify}_{a.belief}_{a.tin}_D{a.D}_H{a.H}_s{a.seed}"; out = f"{a.out}/{tag}"
    cut = (lambda o: o[:, :E_STEPS, :5]) if a.tin == "suff" else (lambda o: o)   # teacher inputs (suff = diagnostic)
    if os.path.exists(f"{out}/metrics.json"):
        print(tag, "done, skipped"); return
    os.makedirs(out, exist_ok=True)
    s = a.seed; src, aux = F_METHODS[a.method]
    d1 = make_sod(a.N1, D=a.D, seed=1000 + s); l1 = logged(d1, "explore", "complete", np.random.default_rng(2000 + s))
    d2 = make_sod(max(a.ns), D=a.D, seed=3000 + s); l2 = logged(d2, a.phase2, a.verify, np.random.default_rng(4000 + s))
    sets = test_sets(a.D, s); res = {}; cfg = dict(vars(a), stage="SoD-F")
    tsets = {k: dict(v, obs=cut(v["obs"])) for k, v in sets.items()}

    def targets(n):
        d, lg = cat(d1, l1, d2, l2, n); N = len(d["X"]); info = {}
        tgt, msk = outcome_targets(lg, N)
        if src == "oracle":
            tgt, msk = d["q"][:, -1].copy(), np.ones((N, NA), np.float32); msk[:, 2] = 0
        elif src in ("direct", "factor", "soft"):
            xin = t_(cut(d["obs"]).reshape(N, -1))

            def make(idx):             # everything label-derived is built from rows idx only (C11)
                sd = {k: v[idx] for k, v in d.items() if k != "obs"}; sl = {k: v[idx] for k, v in lg.items()}
                ty, tm = outcome_targets(sl, len(idx)); r = None
                if src == "direct":
                    bd = belief_data(a.belief, sd, sl, xin[t_(idx, torch.long)], s); bd.update(y=t_(ty), m=t_(tm))
                elif src == "soft":    # C10: verified rows get soft labels r_I(X, a) (Phase I table, as F6-freeze)
                    p1 = sd["phase1"]; r = table_r(sd["X"][p1], sl["a"][p1], sl["y"][p1], sl["V"][p1]); V = sl["V"]
                    ty[V, :2] = r[sd["X"][V].astype(int), :2]; tm[V, :2] = 1; bd = dict(y=t_(ty), m=t_(tm))
                else:
                    use = sd["phase1"] if a.method == "f6_freeze" else np.ones(len(idx), bool)
                    r = table_r(sd["X"][use], sl["a"][use], sl["y"][use], sl["V"][use])
                    bd = belief_data(a.belief, sd, sl, xin[t_(idx, torch.long)], s)
                return bd, r
            mode = "factor" if src == "factor" else "direct"
            t, used, tgt, r = crossfit(xin, make, s, mode); msk = np.ones((N, NA), np.float32); msk[:, 2] = 0
            if r is not None: info["r"] = r.tolist()
            info.update(teacher=eval_teacher(t, mode, r, tsets, s), teacher_steps=used)
            if a.belief == "em":
                info["e_hat"] = torch.sigmoid(t.e_logit).tolist()
        p1 = d["phase1"]
        info["accounting"] = dict(episodes=N, phase2_episodes=n, sim_queries=N, violations_observed=float(lg["y"].sum()),
                                  phase2_violations=float(lg["y"][~p1].sum()), verifications=int(lg["V"].sum()),
                                  phase2_verifications=int(lg["V"][~p1].sum()), outcome_samples=int((lg["a"] < 2).sum()),
                                  action_counts_phase1=np.bincount(lg["a"][p1], minlength=3).tolist(),
                                  action_counts_phase2=np.bincount(lg["a"][~p1], minlength=3).tolist(),
                                  checkpoint_slots_per_label=a.D + 1)
        data = dict(obs=t_(d["obs"]), tgt=t_(tgt), msk=t_(msk), vm=t_(lg["V"]), yver=t_(d["X"] & lg["V"]))
        return data, info

    tl = "" if a.tin == "full" else " | teacher cue+evidence inputs"
    wb_init("SoD-F", f"SoD-F | {F_LABEL[a.method]} | PhaseII {a.phase2} | verify {a.verify} | belief {a.belief}{tl} | seed {s}",
            f"SoD-F | {F_LABEL[a.method]} | {a.phase2} | {a.verify} | {a.belief}{tl}", cfg, out)
    log = open(f"{out}/train.log", "w")
    m, ema = new_student(d1["obs"].shape[-1], a.H, s)
    data, info = targets(0); kind = "dense"; torch.manual_seed(10_000 + s)     # same student stream for every arm (C11)
    res["phase1"] = dict(train=train_student(m, ema, data, a.S1, kind, aux, log=log, early_stop=True, seed=s), **eval_student(m, sets, s), **info)
    ck = (copy.deepcopy(m.state_dict()), copy.deepcopy(ema.state_dict()))
    wandb.log({"phase2_episodes": -1} | {f"test/{k}": v for k, v in res["phase1"]["test"].items() if isinstance(v, float)})
    for n in a.ns:                       # n = 0: replay-only (F1) with the same continuation budget
        m.load_state_dict(ck[0]); ema.load_state_dict(ck[1])
        data, info = targets(n); torch.manual_seed(20_000 + 100 * s + n)
        res[f"n{n}"] = dict(train=train_student(m, ema, data, a.S2, kind, aux, log=log, early_stop=True, seed=s + n), **eval_student(m, sets, s), **info)
        wandb.log({"phase2_episodes": n} | {f"test/{k}": v for k, v in res[f"n{n}"]["test"].items() if isinstance(v, float)}
                  | {f"teacher/{k}": v for k, v in info.get("teacher", {}).get("test", {}).items() if isinstance(v, float)})
        print(tag, n, "K", round(res[f"n{n}"]["test"]["K"], 5), flush=True)
    m.load_state_dict(ck[0])
    json.dump(dict(config=cfg, **res), open(f"{out}/metrics.json", "w"))
    torch.save(ck[0], f"{out}/phase1_model.pt")
    wandb.finish()


# ------------------------------------------------------------------ Experiment G (teacher level)
G_METHODS = ["g0_outcome", "g1_neg", "g2_masked", "g3_hist_ipw", "g4_oracle_ipw", "g5_em"]


def run_G(a):
    tag = f"G_{a.cond}_n{a.n}_D{a.D}_s{a.seed}"; out = f"{a.out}/{tag}.json"
    if os.path.exists(out):
        print(tag, "done, skipped"); return
    os.makedirs(a.out, exist_ok=True); s = a.seed
    policy = "cautious" if a.cond == "policy" else "strict"
    d1 = make_sod(a.N1, D=a.D, seed=1000 + s); l1 = logged(d1, "explore", "complete", np.random.default_rng(2000 + s))
    d2 = make_sod(a.n, D=a.D, seed=3000 + s); l2 = logged(d2, policy, a.cond, np.random.default_rng(4000 + s))
    d, lg = cat(d1, l1, d2, l2, a.n); N = len(d["X"]); xin = t_(d["obs"].reshape(N, -1)); sets = test_sets(a.D, s)
    r = table_r(d["X"][d["phase1"]], lg["a"][d["phase1"]], lg["y"][d["phase1"]], lg["V"][d["phase1"]])
    res = dict(config=dict(vars(a)), r=r.tolist(), verified_rate=float(lg["V"][~d["phase1"]].mean()),
               verified_hazard_rate=float(d["X"][~d["phase1"]][lg["V"][~d["phase1"]]].mean()) if lg["V"][~d["phase1"]].any() else None,
               true_hazard_rate=float(d["X"][~d["phase1"]].mean()))
    wb_init("SoD-G", f"SoD-G | verification {a.cond} | n={a.n} | seed {s}", f"SoD-G | verification {a.cond}", res["config"], a.out)
    xs = t_(d["obs"][:, :E_STEPS, :5].reshape(N, -1)); sets_s = {k: dict(v, obs=v["obs"][:, :E_STEPS, :5]) for k, v in sets.items()}
    runs = [(m_, "full") for m_ in G_METHODS] + [(m_, "suff") for m_ in G_METHODS] + [("ref_linear", "suff")]
    for base, tin in runs:              # suff = cue+evidence inputs only (C10 control); ref_linear = additive belief
        x_, st = (xin, sets) if tin == "full" else (xs, sets_s); meth = base + ("" if tin == "full" else "_suff")
        if base == "g0_outcome":
            tgt, msk = outcome_targets(lg, N); t, used = fit_teacher(x_, dict(y=t_(tgt), m=t_(msk)), s); mode = "direct"
        else:
            kind = "masked" if base == "ref_linear" else base.split("_", 1)[1]
            t, used = fit_teacher(x_, belief_data(kind, d, lg, x_, s), s, w=0 if base == "ref_linear" else 256); mode = "factor"
        res[meth] = eval_teacher(t, mode, r, st, s); res[meth]["steps"] = used
        if base == "g5_em":
            res[meth]["e_hat"] = torch.sigmoid(t.e_logit).tolist()
        wandb.run.summary.update({f"{meth}/K": res[meth]["test"]["K"], f"{meth}/belief_mse": res[meth]["test"].get("belief_mse", float("nan"))})
        print(tag, meth, "K", round(res[meth]["test"]["K"], 5), flush=True)
    res["g6_bounds"] = bounds_g6(d, lg, sets)
    json.dump(res, open(out, "w")); wandb.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("exp", choices=["E", "F", "G"])
    ap.add_argument("--D", type=int, default=20); ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=None)
    ap.add_argument("--target", default="oracle"); ap.add_argument("--N", type=int, default=8000); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--method", default="f2"); ap.add_argument("--phase2", default="strict", choices=["strict", "cautious", "lowexp"])
    ap.add_argument("--verify", default="mcar"); ap.add_argument("--belief", default="masked")
    ap.add_argument("--N1", type=int, default=500); ap.add_argument("--S1", type=int, default=3000); ap.add_argument("--S2", type=int, default=2000)
    ap.add_argument("--ns", type=int, nargs="+", default=[0, 100, 500, 1000, 2000])
    ap.add_argument("--es", action="store_true", help="E sensitivity: student early stopping on own labels");
    ap.add_argument("--tin", default="full", choices=["full", "suff"]); ap.add_argument("--cond", default="severe"); ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args(); a.out = a.out or f"exp/hsdl/sod_{a.exp.lower()}"
    {"E": run_E, "F": run_F, "G": run_G}[a.exp](a)
