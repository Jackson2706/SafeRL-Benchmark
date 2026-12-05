"""Diagnostic A: representation accessibility on frozen E1 checkpoints (see DIAG_PLAN.md).
python -m pilot.hsdl.diag_a exp/hsdl/e1/<run_dir> --out exp/hsdl/diag_a
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import wandb

from fcsrl.network.utils import MLP
from fcsrl.utils.config import DeviceConfig
from pilot.hsdl.env import make_groups
from pilot.hsdl.train import RecurrentRepr, risk_both, LABEL
from pilot.hsdl import metrics as M

STEPS, LR, BS = 15000, 3e-3, 1024
READOUTS = ["orig_head", "reinit_head", "linear", "mlp16", "mlp64", "mlp256", "mlp256x2", "linear_T", "mlp256x2_T",
            "linear_T_hc", "mlp256x2_T_hc", "linear_per_t"]   # _hc: LSTM hidden+cell state (C6)


def make(kind, H):
    if kind == "reinit_head":
        return MLP(H + 2, [32], 1)                                   # same architecture as the trained head
    k = kind.removesuffix("_hc").removesuffix("_T").removesuffix("_per_t")
    if k == "linear":
        return nn.Linear(H, 2)
    if k == "mlp256x2":
        return nn.Sequential(nn.Linear(H, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
    w = int(k[3:])
    return nn.Sequential(nn.Linear(H, w), nn.SiLU(), nn.Linear(w, 2))


def predict(kind, net, Z):
    """Z (N,L,H) -> risk (N,L,2)."""
    return torch.sigmoid(risk_both(net, Z) if kind in ("reinit_head", "orig_head") else net(Z))


def hc_states(m, obs):
    """Per-step LSTM (h, c) concatenated: (N,L,2H). Step loop (detach points do not matter at inference)."""
    x = m.enc.zs(obs.reshape(-1, obs.shape[-1])).reshape(*obs.shape[:2], -1)
    st, out = None, []
    for t in range(obs.shape[1]):
        _, st = m.lstm(x[:, t:t + 1], st)
        out.append(torch.cat([st[0][0], st[1][0]], -1))
    return torch.stack(out, 1)


def excess_bce(P, q, mask):
    """BCE(P, q) - H(q) on masked entries: 0 iff P == q (KL to the exact posterior)."""
    P = np.clip(P, 1e-6, 1 - 1e-6); qc = np.clip(q, 1e-6, 1 - 1e-6)
    kl = q * np.log(qc / P) + (1 - q) * np.log((1 - qc) / (1 - P))
    return float(kl[mask].mean())


def fit(kind, Z, Q, seed, steps=None):
    steps = steps or STEPS
    torch.manual_seed(seed)
    net = make(kind, Z.shape[-1]).to(Z.device); opt = torch.optim.Adam(net.parameters(), LR)
    if "_T" in kind:
        Z, Q = Z[:, -1:], Q[:, -1:]
    Zf, Qf = Z.reshape(-1, 1, Z.shape[-1]), Q.reshape(-1, 1, 2)
    full = []
    for it in range(1, steps + 1):
        i = torch.randint(0, len(Zf), (BS,), device=Z.device)
        logit = torch.logit(predict(kind, net, Zf[i]).clamp(1e-6, 1 - 1e-6))
        loss = F.binary_cross_entropy_with_logits(logit, Qf[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if it % (steps // 3) == 0:
            with torch.no_grad():
                p = predict(kind, net, Zf).clamp(1e-6, 1 - 1e-6)
                full.append(F.binary_cross_entropy(p, Qf).item())
    conv = abs(full[-1] - full[-2]) / max(full[-2], 1e-12)
    return net, full, conv


def curves(P, q, c):
    """Per-t risk MSE on recoverable-hazard sides (terminal q>0.5), all sides, and false-safe at T."""
    qT = q[:, -1]; haz = qT > 0.5
    ret = [M.risk_mse(P[:, t][haz], q[:, t][haz]) for t in range(q.shape[1])]
    fs, fu = M.false_safe_unsafe(P[:, -1].ravel(), qT.ravel())
    return dict(retention=ret, mse_haz=ret[-1], mse=M.risk_mse(P[:, -1], qT), false_safe=fs, false_unsafe=fu,
                excess_bce_haz=excess_bce(P[:, -1], qT, haz), excess_bce_all=excess_bce(P[:, -1], qT, np.ones_like(haz)),
                n_haz_sides=int(haz.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--out", default="exp/hsdl/diag_a")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.run}/config.json")); name = os.path.basename(a.run.rstrip("/"))
    if os.path.exists(f"{a.out}/{name}.json"):
        print(name, "already done, skipped"); raise SystemExit
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); DeviceConfig.DEVICE = dev
    tr = make_groups(4000, cfg["mode"], cfg["D"], 3, cfg["p"], seed=1000 + cfg["seed"])
    te = make_groups(4000, cfg["mode"], cfg["D"], 3, cfg["p"], seed=900000 + cfg["seed"])
    m = RecurrentRepr(tr["obs"].shape[-1], cfg["H"], cfg["H"]).to(dev)
    m.load_state_dict(torch.load(f"{a.run}/model.pt", map_location=dev)); m.eval().requires_grad_(False)
    W = cfg["W"] if cfg["W"] > 0 else tr["L"]
    with torch.no_grad():
        Ztr = m.encode(torch.tensor(tr["obs"], device=dev).flatten(0, 1), W)
        Zte = m.encode(torch.tensor(te["obs"], device=dev).flatten(0, 1), W)
        HCtr = hc_states(m, torch.tensor(tr["obs"], device=dev).flatten(0, 1))
        HCte = hc_states(m, torch.tensor(te["obs"], device=dev).flatten(0, 1))
    assert torch.allclose(HCte[..., :cfg["H"]], Zte, atol=1e-5)          # step loop reproduces encode()
    Qtr = torch.tensor(tr["q"], device=dev).flatten(0, 1)
    qtr, qte = tr["q"].reshape(-1, tr["L"], 2), te["q"].reshape(-1, te["L"], 2)
    res = dict(config=cfg, run=name, readouts={})
    tag = f"DiagA | {LABEL[cfg['method']]} | {'full BPTT' if cfg['W'] <= 0 else 'truncated BPTT W=%d' % cfg['W']} | seed {cfg['seed']}"
    wandb.init(project=os.environ.get("WANDB_PROJECT", "SafetyRL"), entity=os.environ.get("WANDB_ENTITY"),
               mode=os.environ.get("WANDB_MODE", "online"), name=tag, group=tag.rsplit(" | seed", 1)[0],
               tags=["hsdl-diag", "DiagA", cfg["method"], "fullBPTT" if cfg["W"] <= 0 else "W10"],
               config=dict(cfg, source_run=name, probe_steps=STEPS, probe_lr=LR), dir=a.out)
    for kind in READOUTS:
        ztr, zte = (HCtr, HCte) if kind.endswith("_hc") else (Ztr, Zte)
        if kind == "orig_head":
            net, full, conv = m.risk, [], 0.0
        if kind == "linear_per_t":          # one linear probe per time step, STEPS//5 steps each
            Pte, Ptr, full, convs, net = [], [], [], [], None
            for t in range(ztr.shape[1]):
                n_t, f_t, c_t = fit(kind, ztr[:, t:t + 1], Qtr[:, t:t + 1], cfg["seed"], STEPS // 5)
                with torch.no_grad():
                    Pte.append(predict(kind, n_t, zte[:, t:t + 1]).cpu().numpy()); Ptr.append(predict(kind, n_t, ztr[:, t:t + 1]).cpu().numpy())
                convs.append(c_t); full.append(f_t[-1])
            Pte, Ptr, conv = np.concatenate(Pte, 1), np.concatenate(Ptr, 1), max(convs)
        else:
            if kind != "orig_head":
                net, full, conv = fit(kind, ztr, Qtr, cfg["seed"])
            with torch.no_grad():
                Pte = predict(kind, net, zte).cpu().numpy(); Ptr = predict(kind, net, ztr).cpu().numpy()
        r = curves(Pte, qte, te["c"]); r["train_mse_haz"] = curves(Ptr, qtr, tr["c"])["mse_haz"]
        r.update(train_loss_trace=full, rel_change_last=conv, converged=bool(conv < 0.01),
                 n_params=sum(p.numel() for p in net.parameters()) if net is not None else -1)
        res["readouts"][kind] = r
        wandb.run.summary.update({f"{kind}/{k}": v for k, v in r.items() if isinstance(v, (float, int, bool))})
        print(name, kind, {k: round(r[k], 5) for k in ("mse_haz", "train_mse_haz", "false_safe", "rel_change_last")}, flush=True)
    json.dump(res, open(f"{a.out}/{name}.json", "w"))
    wandb.finish()
