"""Diagnostic A2 (after Codex C7): (1) probes fit on FRESH episodes never seen by the encoder;
(2) cross-time transfer of linear probes (fit at t_fit, test at every t) with matched budgets, to test
whether the risk encoding drifts during the silent delay. Prior baseline reported for reference.
python -m pilot.hsdl.diag_a2 exp/hsdl/e1/<run_dir> --out exp/hsdl/diag_a2
"""
import argparse, json, os
import numpy as np, torch

from fcsrl.utils.config import DeviceConfig
from pilot.hsdl.env import make_groups
from pilot.hsdl.train import RecurrentRepr
from pilot.hsdl.diag_a import fit, predict, excess_bce
from pilot.hsdl import metrics as M

T_FIT = [3, 10, 16, 22]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--out", default="exp/hsdl/diag_a2")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.run}/config.json")); name = os.path.basename(a.run.rstrip("/"))
    if os.path.exists(f"{a.out}/{name}.json"):
        raise SystemExit
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); DeviceConfig.DEVICE = dev
    kw = dict(mode=cfg["mode"], D=cfg["D"], E=3, p=cfg["p"])
    fresh = make_groups(4000, seed=700000 + cfg["seed"], **kw)      # never seen by encoder or E1 probes
    te = make_groups(4000, seed=900000 + cfg["seed"], **kw)
    m = RecurrentRepr(fresh["obs"].shape[-1], cfg["H"], cfg["H"]).to(dev)
    m.load_state_dict(torch.load(f"{a.run}/model.pt", map_location=dev)); m.eval().requires_grad_(False)
    W = cfg["W"] if cfg["W"] > 0 else fresh["L"]
    with torch.no_grad():
        Zf = m.encode(torch.tensor(fresh["obs"], device=dev).flatten(0, 1), W)
        Zt = m.encode(torch.tensor(te["obs"], device=dev).flatten(0, 1), W)
    Qf = torch.tensor(fresh["q"], device=dev).flatten(0, 1)
    qte = te["q"].reshape(-1, te["L"], 2); haz = qte[:, -1] > 0.5
    prior = np.full_like(qte[:, -1], cfg["p"] / 2)
    res = dict(run=name, config=cfg, prior_mse_haz=M.risk_mse(prior[haz], qte[:, -1][haz]),
               prior_excess_bce_haz=excess_bce(prior, qte[:, -1], haz))
    for kind in ("linear_T", "mlp256x2_T"):                          # fresh-data decision-step probes
        net, full, conv = fit(kind, Zf, Qf, cfg["seed"])
        with torch.no_grad():
            P = predict(kind, net, Zt[:, -1:]).cpu().numpy()[:, 0]
        res[f"fresh_{kind}"] = dict(mse_haz=M.risk_mse(P[haz], qte[:, -1][haz]), excess_bce_haz=excess_bce(P, qte[:, -1], haz),
                                    rel_change_last=conv)
    transfer = {}
    for tf in T_FIT:                                                 # cross-time transfer, 15000 steps each
        net, full, conv = fit("linear_T", Zf[:, :tf + 1], Qf[:, :tf + 1], cfg["seed"])   # "_T" = fit at last given step = tf
        with torch.no_grad():
            P = torch.sigmoid(net(Zt)).cpu().numpy()
        transfer[tf] = dict(mse_haz_by_t=[M.risk_mse(P[:, t][haz], qte[:, t][haz]) for t in range(te["L"])], rel_change_last=conv)
    res["transfer"] = transfer
    json.dump(res, open(f"{a.out}/{name}.json", "w"))
    print(name, "prior", round(res["prior_mse_haz"], 4), {k: round(v["mse_haz"], 5) for k, v in res.items() if k.startswith("fresh_")},
          {tf: [round(v["mse_haz_by_t"][t], 4) for t in T_FIT] for tf, v in transfer.items()}, flush=True)
