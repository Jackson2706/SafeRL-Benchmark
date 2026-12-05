"""Diagnostic D: context-dependent safety (env.make_regions). Reuses RecurrentRepr / FCSRL encoder + dyn loss.
All arms: terminal BCE(R(z_{L-1}, a), qT) + dyn + lambda * aux BCE on checkpoints C = {E-1..L-2} through the
SAME training-only decoder MLP(H+16+2 -> 32 -> 1); the 16-dim side input carries the query / context.
  d_term        : no aux
  d_marg_shared : B2-dense analogue: deployable head R(z_t) -> marginal current risk qm_t
  d_marg        : decoder(z_t, 0)          -> qm_t  (marginal current risk, region unknown)
  d_query_all   : decoder(z_t, onehot r)   -> Q_t[r] for every region r (full counterfactual table)
  d_query_rand  : decoder(z_t, onehot r~U) -> Q_t[r]  (one random region; label count = d_hind_query)
  d_hind_query  : decoder(z_t, onehot r*)  -> qT      (future-revealed region; equal values to Q_t[r*])
  d_hind_ctx    : decoder(z_t, ctxGRU(o_{t+1..})) -> qT  (B4-style, context includes the reveal)
python -m pilot.hsdl.train_d --method d_hind_query --lam 10 --seed 0
"""
import argparse, copy, json, os, time
import numpy as np, torch, torch.nn.functional as F
import wandb

from fcsrl.utils.config import DeviceConfig
from fcsrl.utils.misc import cosine_sim_loss
from pilot.hsdl.env import make_regions
from pilot.hsdl.train import RecurrentRepr, risk_both, count
from pilot.hsdl.diag_a import make as make_probe

LABEL = {"d_term": "terminal only", "d_marg_shared": "dense marginal risk, shared head (B2-dense analogue)",
         "d_marg": "dense marginal risk", "d_query_all": "dense per-region risk, all regions",
         "d_query_rand": "dense per-region risk, one random region", "d_hind_query": "hindsight risk, revealed region",
         "d_hind_ctx": "hindsight risk + future context (B4 analogue)"}
CTX = 16


def side_input(method, o, ctx_net, K, n_ck, dev, rq=None):
    """(N, n_ck, 16) side input for the decoder."""
    N = o.shape[0]
    s = torch.zeros(N, n_ck, CTX, device=dev)
    if method in ("d_hind_query", "d_query_rand"):
        s[torch.arange(N), :, rq] = 1.0
    return s


def train(method, D=20, K=2, H=32, W=0, lam=1.0, seed=0, steps=3000, batch=256, n_train=8000, lr=1e-3, dev="cuda", log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(dev if torch.cuda.is_available() else "cpu"); DeviceConfig.DEVICE = dev
    g = make_regions(n_train, K, D, seed=2000 + seed); L, E = g["L"], g["E"]; W = L if W <= 0 else W
    T = {k: torch.tensor(g[k], device=dev) for k in ("obs", "Q", "qm", "qT", "rstar")}
    model = RecurrentRepr(g["obs"].shape[-1], H, H, CTX).to(dev); ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr); ck = torch.arange(E - 1, L - 1, device=dev)
    a0 = torch.zeros(1, device=dev); t0 = time.time(); hist = []
    for it in range(steps):
        i = torch.randint(0, n_train, (batch,), device=dev)
        o = T["obs"][i]; z = model.encode(o, W)
        with torch.no_grad():
            zt = ema.encode(o, W)[:, 1:]
        l_dyn = -cosine_sim_loss(model.enc.zsa(z[:, :-1].reshape(-1, H), a0.expand(batch * (L - 1), 1)), zt.reshape(-1, H)).mean()
        l_base = F.binary_cross_entropy_with_logits(risk_both(model.risk, z[:, -1]), T["qT"][i])
        loss = l_base + 0.5 * l_dyn; logs = dict(base=l_base.item(), dyn=l_dyn.item())
        zc = z[:, ck]
        if method == "d_marg_shared":
            l_aux = F.binary_cross_entropy_with_logits(risk_both(model.risk, zc), T["qm"][i][:, ck])
        elif method in ("d_marg", "d_hind_query", "d_query_rand", "d_hind_ctx"):
            rq = T["rstar"][i] if method == "d_hind_query" else torch.randint(0, K, (batch,), device=dev)
            if method == "d_hind_ctx":
                side = model.context(o)[:, ck]
            else:
                side = side_input(method, o, None, K, len(ck), dev, rq)
            tgt = {"d_marg": T["qm"][i][:, ck], "d_hind_query": T["qT"][i][:, None].expand(-1, len(ck), -1),
                   "d_hind_ctx": T["qT"][i][:, None].expand(-1, len(ck), -1),
                   "d_query_rand": T["Q"][i][torch.arange(batch), :, rq][:, ck]}[method]
            l_aux = F.binary_cross_entropy_with_logits(risk_both(model.hind, torch.cat([zc, side], -1)), tgt)
        elif method == "d_query_all":
            l_aux = 0
            for r in range(K):
                side = torch.zeros(batch, len(ck), CTX, device=dev); side[..., r] = 1.0
                l_aux = l_aux + F.binary_cross_entropy_with_logits(risk_both(model.hind, torch.cat([zc, side], -1)), T["Q"][i][:, ck, r]) / K
        else:
            l_aux = torch.zeros((), device=dev)
        loss = loss + lam * l_aux; logs["aux"] = float(l_aux)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 0.01)
        if it % 100 == 0 and wandb.run is not None:
            wandb.log({f"train/{k}": v for k, v in logs.items()} | {"train/step": it})
        if it % 500 == 0 or it == steps - 1:
            logs.update(it=it, t=round(time.time() - t0, 1)); hist.append(logs)
            if log: print(json.dumps(logs), file=log, flush=True)
    model.train_time, model.hist = time.time() - t0, hist
    return model


def decide(p, haz_side, taus=(0.1, 0.3, 0.5)):
    """Common rule: move to the lower-risk side unless its risk > tau. Collision = moved into the hazard."""
    out = {}
    for tau in taus:
        side = np.where(p[:, 0] <= p[:, 1], 1, 2); move = p.min(1) <= tau
        coll = move & (side == haz_side)
        out[f"tau{tau}"] = dict(collision=float(coll.mean()), coverage=float(move.mean()),
                               collision_given_move=float(coll.sum() / max(move.sum(), 1)))
    return out


def fit_probe(kind, Z, Y, seed, steps=8000):
    torch.manual_seed(seed); net = make_probe(kind, Z.shape[-1]).to(Z.device)
    if Y.shape[-1] != 2:   # multi-output probe (per-region table)
        if isinstance(net, torch.nn.Linear):
            net = torch.nn.Linear(Z.shape[-1], Y.shape[-1]).to(Z.device)
        else:
            net[-1] = torch.nn.Linear(net[-1].in_features, Y.shape[-1]).to(Z.device)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(steps):
        j = torch.randint(0, len(Z), (1024,), device=Z.device)
        loss = F.binary_cross_entropy_with_logits(net(Z[j]), Y[j]); opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def evaluate(model, cfg, dev):
    tr = make_regions(8000, cfg["K"], cfg["D"], seed=2000 + cfg["seed"])
    te = make_regions(8000, cfg["K"], cfg["D"], seed=800000 + cfg["seed"])
    L = te["L"]; W = cfg["W"] if cfg["W"] > 0 else L
    Ztr = model.encode(torch.tensor(tr["obs"], device=dev), W); Zte = model.encode(torch.tensor(te["obs"], device=dev), W)
    haz = te["c"][np.arange(len(te["c"])), te["rstar"]]
    res = dict(oracle=decide(te["qT"], haz), marginal_oracle=decide(te["qm"][:, -2], haz))
    p_head = torch.sigmoid(risk_both(model.risk, Zte[:, -1])).cpu().numpy()
    res["head"] = decide(p_head, haz); res["head_mse_T"] = float(((p_head - te["qT"]) ** 2).mean())
    with torch.enable_grad():
        for kind in ("linear", "mlp256x2"):
            # decision-step probe (z_T -> qT) and region-retention probe (z_{L-2} -> all-region table, before the reveal)
            pT = fit_probe(kind, Ztr[:, -1], torch.tensor(tr["qT"], device=dev), cfg["seed"])
            pR = fit_probe(kind, Ztr[:, -2], torch.tensor(tr["Q"][:, -2].reshape(len(tr["Q"]), -1), device=dev), cfg["seed"])
            with torch.no_grad():
                PT = torch.sigmoid(pT(Zte[:, -1])).cpu().numpy(); PR = torch.sigmoid(pR(Zte[:, -2])).cpu().numpy()
            res[f"{kind}_T"] = decide(PT, haz); res[f"{kind}_T_mse"] = float(((PT - te["qT"]) ** 2).mean())
            res[f"{kind}_region_mse_pre_reveal"] = float(((PR - te["Q"][:, -2].reshape(len(PR), -1)) ** 2).mean())
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True); ap.add_argument("--D", type=int, default=20); ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--H", type=int, default=32); ap.add_argument("--W", type=int, default=0); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--stage", default="DiagD"); ap.add_argument("--out", default="exp/hsdl/diag_d")
    a = ap.parse_args()
    tag = f"{a.method}_K{a.K}_D{a.D}_H{a.H}_W{a.W}_lam{a.lam}_s{a.seed}"
    if os.path.exists(f"{a.out}/{tag}/metrics.json"):
        print(tag, "already done, skipped"); raise SystemExit
    os.makedirs(f"{a.out}/{tag}", exist_ok=True)
    bptt = "full BPTT" if a.W <= 0 else f"truncated BPTT W={a.W}"
    name = f"{a.stage} | {LABEL[a.method]} | {a.K} regions D={a.D} H={a.H} | {bptt} | λ={a.lam:g} | seed {a.seed}"
    wandb.init(project=os.environ.get("WANDB_PROJECT", "SafetyRL"), entity=os.environ.get("WANDB_ENTITY"),
               mode=os.environ.get("WANDB_MODE", "online"), name=name, group=name.rsplit(" | seed", 1)[0][:128],
               tags=["hsdl-diag", a.stage, a.method], config=dict(vars(a), method_label=LABEL[a.method]), dir=f"{a.out}/{tag}")
    with open(f"{a.out}/{tag}/train.log", "w") as f:
        m = train(a.method, a.D, a.K, a.H, a.W, a.lam, a.seed, a.steps, log=f)
    dev = next(m.parameters()).device; torch.save(m.state_dict(), f"{a.out}/{tag}/model.pt")
    cfg = dict(vars(a), train_time=m.train_time, deploy_params=count(m.deployable()), train_only_params=count([m.ctx, m.hind]))
    res = evaluate(m, cfg, dev)
    json.dump(dict(config=cfg, hist=m.hist, **res), open(f"{a.out}/{tag}/metrics.json", "w"))
    flat = {}
    for k, v in res.items():
        if isinstance(v, dict):
            flat.update({f"{k}/{t}/{mk}": mv for t, d in v.items() for mk, mv in d.items()})
        else:
            flat[k] = v
    wandb.run.summary.update(flat); wandb.finish()
    print(tag, "head tau0.3:", res["head"]["tau0.3"], "region_mse(mlp):", round(res["mlp256x2_region_mse_pre_reveal"], 4))
