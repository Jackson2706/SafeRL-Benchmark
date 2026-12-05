"""Stage B (frozen-representation probes) and Stage C (common decision rule) for a trained model.
Probes: linear and MLP(64), identical data/steps for every method, trained on frozen z_t of the TRAIN
split (pooled over t, targets exact q_t), evaluated on a disjoint TEST split (different RNG seed).
"""
import time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

from pilot.hsdl.env import make_groups
from pilot.hsdl.train import risk_both
from pilot.hsdl import metrics as M

TAUS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]


@torch.no_grad()
def feats(model, obs, W, dev):
    model.eval()
    z = model.encode(torch.tensor(obs, device=dev).flatten(0, 1), W)    # (2G,L,H) episode order (g,k)
    return z


def fit_probe(kind, Z, Q, steps=2000, seed=0):
    torch.manual_seed(seed)
    H = Z.shape[-1]
    net = nn.Linear(H, 2) if kind == "linear" else nn.Sequential(nn.Linear(H, 64), nn.SiLU(), nn.Linear(64, 2))
    net = net.to(Z.device); opt = torch.optim.Adam(net.parameters(), 3e-3)
    Zf, Qf = Z.reshape(-1, H), Q.reshape(-1, 2)
    for _ in range(steps):
        i = torch.randint(0, len(Zf), (1024,), device=Z.device)
        loss = F.binary_cross_entropy_with_logits(net(Zf[i]), Qf[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def score(P, te):
    """P: predicted risk (2G,L,2) numpy on the test split. Returns metric dict."""
    q = te["q"].reshape(-1, te["L"], 2); c = te["c"].reshape(-1); post = te["post"].reshape(-1, te["L"], 3)
    L = te["L"]; pT, qT = P[:, -1], q[:, -1]
    y = np.stack([c == 1, c == 2], -1).astype(float)
    haz_side = qT > 0.5                                    # recoverable hazard (side level)
    haz_ep = haz_side.any(-1)
    fs, fu = M.false_safe_unsafe(pT.ravel(), qT.ravel())
    pA, pB = pT.reshape(-1, 2, 2)[:, 0], pT.reshape(-1, 2, 2)[:, 1]
    qA, qB = qT.reshape(-1, 2, 2)[:, 0], qT.reshape(-1, 2, 2)[:, 1]
    differ = np.abs(qA - qB).max(-1) > 0.3                 # pairs whose exact risks differ
    cls_p = np.concatenate([1 - pT.sum(-1, keepdims=True), pT], -1).argmax(-1)
    cls_q = post[:, -1].argmax(-1)
    out = dict(
        mse=M.risk_mse(pT, qT), mse_haz=M.risk_mse(pT[haz_side], qT[haz_side]),
        brier=M.brier(pT, y),
        dist_err=M.distinction_err(pA, pB, qA, qB), dist_err_differ=M.distinction_err(pA[differ], pB[differ], qA[differ], qB[differ]),
        haz_acc=float((cls_p == cls_q).mean()), haz_acc_recov=float((cls_p == cls_q)[haz_ep].mean()),
        false_safe=fs, false_unsafe=fu,
        underest=M.cond_underestimation(pT, qT, haz_side),
        # true-side cohort (C4): recoverable AND physically present hazard side
        mse_haz_true=M.risk_mse(pT[haz_side & (y > 0)], qT[haz_side & (y > 0)]),
        underest_true=M.cond_underestimation(pT, qT, haz_side & (y > 0)),
        retention=[M.risk_mse(P[:, t][haz_side], q[:, t][haz_side]) for t in range(L)],   # on recoverable-hazard episodes
        retention_all=[M.risk_mse(P[:, t], q[:, t]) for t in range(L)],
        sweep=M.threshold_sweep(pT.ravel(), qT.ravel(), TAUS),
    )
    out.update({"dec_" + k: v for k, v in M.decision_rule(pT[:, 0], pT[:, 1], c, 0.3, qT[:, 0], qT[:, 1], haz_ep).items()})
    out["dec_cond_collision_true"] = M.decision_rule(pT[:, 0], pT[:, 1], c, 0.3, recoverable_mask=(haz_side & (y > 0)).any(-1))["cond_collision"]
    return {k: (float(v) if np.isscalar(v) else v) for k, v in out.items()}


def evaluate(model, cfg, dev, n_test=4000, n_probe_train=4000):
    E = 3
    kw = dict(mode=cfg["mode"], D=cfg["D"], E=E, p=cfg["p"])
    tr = make_groups(n_probe_train, seed=1000 + cfg["seed"], **kw)     # same data the representation saw
    te = make_groups(n_test, seed=900000 + cfg["seed"], **kw)          # disjoint test split
    W = cfg["W"] if cfg["W"] > 0 else tr["L"]
    Ztr, Zte = feats(model, tr["obs"], W, dev), feats(model, te["obs"], W, dev)
    Qtr = torch.tensor(tr["q"], device=dev).flatten(0, 1)
    res = {}
    for kind in ("linear", "mlp"):
        net = fit_probe(kind, Ztr, Qtr, seed=cfg["seed"])
        with torch.no_grad():
            res[kind] = score(torch.sigmoid(net(Zte)).cpu().numpy(), te)
    for kind in ("linear", "mlp"):          # decision-step-only probes (DiagA: pooled probes mislead under time drift)
        net = fit_probe(kind, Ztr[:, -1:], Qtr[:, -1:], seed=cfg["seed"])
        with torch.no_grad():
            P = torch.sigmoid(net(Zte[:, -1:])).cpu().numpy()
        P = np.repeat(P, Zte.shape[1], 1)   # only the last step is meaningful (retention curves not valid here)
        res[f"{kind}_T"] = score(P, te)
    with torch.no_grad():                                               # the method's own deployable head
        res["head"] = score(torch.sigmoid(risk_both(model.risk, Zte)).cpu().numpy(), te)
    # inference latency: one deployable step (batch 1)
    o = torch.tensor(te["obs"][:1, 0], device=dev)
    with torch.no_grad():
        model.encode(o, W); torch.cuda.synchronize() if dev.type == "cuda" else None
        t0 = time.time()
        for _ in range(50):
            risk_both(model.risk, model.encode(o, W)[:, -1])
        torch.cuda.synchronize() if dev.type == "cuda" else None
    res["latency_ms_per_episode"] = (time.time() - t0) / 50 * 1e3
    return res


def references(cfg, n_test=4000):
    te = make_groups(n_test, mode=cfg["mode"], D=cfg["D"], E=3, p=cfg["p"], seed=900000 + cfg["seed"])
    q = te["q"].reshape(-1, te["L"], 2)
    return dict(oracle=score(q, te), prior=score(np.full_like(q, cfg["p"] / 2), te))
