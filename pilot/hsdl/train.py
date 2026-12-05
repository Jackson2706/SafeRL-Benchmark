"""Stage A: representation learning on the Delayed Hazard POMDP (see DESIGN.md).

python -m pilot.hsdl.train --method hsdl --mode hidden_near --W 10 --seed 0 --out exp/hsdl/e1
Methods: b1 (recurrent FCSRL), b2 (recurrent distillation), b3 (balanced b2), b4 (individual hindsight),
hsdl (paired hindsight), hsdl_b4 (both).
"""
import argparse, copy, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import wandb

from fcsrl.network.representation import Encoder      # reused FCSRL perception encoder (zs) + dynamics head (zsa)
from fcsrl.utils.misc import cosine_sim_loss            # reused FCSRL dynamics-consistency loss
from fcsrl.network.utils import MLP
from fcsrl.utils.config import DeviceConfig
from pilot.hsdl.env import make_groups

LABEL = {"b1": "B1 recurrent FCSRL-MC", "b2": "B2 distill", "b3": "B3 balanced distill",
         "b2_dense": "B2-dense distill (control)", "b4": "B4 individual hindsight",
         "b4c": "B4c centred hindsight (control)", "hsdl": "HSDL paired hindsight",
         "hsdl_rp": "HSDL random-pair (control)", "hsdl_b4": "HSDL+B4",
         # Diagnostic B arms: terminal BCE + lambda * BCE aux on the same checkpoints C
         "sup_cur_shared": "cur-risk shared head", "sup_cur_sep": "cur-risk sep head",
         "sup_fut": "future-risk sep head", "sup_fut_ctx": "future-risk + context",
         "sup_cur_ctx": "cur-risk + context", "sup_fut_ctxonly": "context only (control)"}
SUP = {"sup_cur_shared": ("cur", "shared", "zero"), "sup_cur_sep": ("cur", "sep", "zero"),
       "sup_fut": ("fut", "sep", "zero"), "sup_fut_ctx": ("fut", "sep", "suffix"),
       "sup_cur_ctx": ("cur", "sep", "suffix"), "sup_fut_ctxonly": ("fut", "ctxonly", "suffix")}   # (target, head, context)
AUX = {"b4": (1, 0), "b4c": (1, 0), "hsdl": (0, 1), "hsdl_rp": (0, 1), "hsdl_b4": (1, 1)}   # (individual, paired) hindsight weights


class RecurrentRepr(nn.Module):
    """Deployable part: obs -> FCSRL Encoder.zs -> LSTM -> z_t. Plus training-only modules."""
    def __init__(self, o_dim, z_dim=32, H=32, ctx_dim=16):
        super().__init__()
        self.enc = Encoder(o_dim, 1, z_dim, H, hidden_dims=[64, 64])   # zsa_net(H+1 -> H) used as dyn predictor
        assert z_dim == H, "zsa input is z_dim; keep z_dim == H"
        self.lstm = nn.LSTM(z_dim, H, batch_first=True)
        self.risk = MLP(H + 2, [32], 1)                                 # deployable risk head R(z, a)
        # training-only
        self.ctx = nn.GRU(o_dim, ctx_dim, batch_first=True)
        self.hind = MLP(H + ctx_dim + 2, [32], 1)                       # hindsight decoder H(z_t, c_t, a)

    def deployable(self):
        return [self.enc.zs_net, self.lstm, self.risk]

    def encode(self, obs, W):
        """obs (N,L,o). Truncated BPTT: LSTM state detached every W steps. Causal by construction."""
        N, L, _ = obs.shape
        x = self.enc.zs(obs.reshape(N * L, -1)).reshape(N, L, -1)
        out, state = [], None
        for s in range(0, L, W):
            if state is not None:
                state = tuple(h.detach() for h in state)
            o, state = self.lstm(x[:, s:s + W], state)
            out.append(o)
        return torch.cat(out, 1)                                        # (N,L,H)

    def context(self, obs):
        """c_t = summary of o_{t+1..L-1} (zeros at t=L-1). Training only; never enters encode()."""
        rev, _ = self.ctx(obs.flip(1))
        c = rev.flip(1)                                                 # c[:,t] summarises o_t..o_{L-1}
        return torch.cat([c[:, 1:], torch.zeros_like(c[:, :1])], 1)


def risk_both(head, feats):
    """head(feats ++ onehot(a)) for a in (left,right) -> logits (..., 2)."""
    eye = torch.eye(2, device=feats.device)
    outs = [head(torch.cat([feats, eye[a].expand(*feats.shape[:-1], 2)], -1)) for a in range(2)]
    return torch.cat(outs, -1)


def train(method, mode="hidden_near", D=20, E=3, p=0.2, H=32, W=0, lam=1.0, seed=0, steps=3000,
          batch=128, n_train=4000, lr=1e-3, dyn_coef=0.5, ddim=8, device="cuda", log=None, ctx_mode="suffix", ck_mode="all"):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    DeviceConfig.DEVICE = dev                    # FCSRL Encoder.zs moves inputs to this device
    data = make_groups(n_train, mode, D, E, p, ddim=ddim, seed=1000 + seed)       # train split
    L = data["L"]; W = L if W <= 0 else W
    obs = torch.tensor(data["obs"], device=dev); q = torch.tensor(data["q"], device=dev)
    c = torch.tensor(data["c"], device=dev)
    model = RecurrentRepr(obs.shape[-1], H, H).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr)
    ck = torch.arange(E - 1, L - 1, device=dev)                                    # hindsight checkpoints
    if ck_mode != "all":            # DiagB: single early / late checkpoint, same aux weight (mean over 1)
        ck = ck[:1] if ck_mode == "early" else ck[-1:]
    # B3: groups containing a recoverable hazard (observable criterion, not privileged c)
    haz = (q[:, :, -1].amax((1, 2)) > 0.5).cpu().numpy()
    w = np.where(haz, 0.5 / max(haz.sum(), 1), 0.5 / max((~haz).sum(), 1)) if method == "b3" else None
    a_noop = torch.zeros(1, device=dev)
    t0 = time.time(); hist = []
    for it in range(steps):
        idx = torch.as_tensor(np.random.choice(n_train, batch, p=w), device=dev)
        o = obs[idx].flatten(0, 1); qq = q[idx].flatten(0, 1); cc = c[idx].flatten(0, 1)   # (2B,L,.)
        z = model.encode(o, W)
        # FCSRL dynamics consistency (adapted to recurrent z): zsa(z_t, a) vs EMA z_{t+1}
        with torch.no_grad():
            z_tgt = ema.encode(o, W)[:, 1:]
        pred = model.enc.zsa(z[:, :-1].reshape(-1, H), a_noop.expand(o.shape[0] * (L - 1), 1))
        loss_dyn = -cosine_sim_loss(pred, z_tgt.reshape(-1, H)).mean()
        logs = {"dyn": loss_dyn.item()}
        if method == "b1":   # FCSRL-style realised discounted feasibility target at every t (Monte Carlo)
            disc = 0.9 ** (L - 1 - torch.arange(L, device=dev)).float()
            F_t = disc[None, :, None] * torch.stack([cc == 1, cc == 2], -1).float()[:, None]
            loss_safe = F.mse_loss(torch.sigmoid(risk_both(model.risk, z)), F_t)
        elif method == "b2_dense":   # control: causal distillation of q_t at every checkpoint + decision step
            tt = torch.cat([ck, torch.tensor([L - 1], device=dev)])
            loss_safe = F.binary_cross_entropy_with_logits(risk_both(model.risk, z[:, tt]), qq[:, tt])
        else:                # B2 base: distillation of exact conditional risk at the decision step
            loss_safe = F.binary_cross_entropy_with_logits(risk_both(model.risk, z[:, -1]), qq[:, -1])
        loss = loss_safe + dyn_coef * loss_dyn
        logs["safe"] = loss_safe.item()
        if method in SUP:
            tgt_kind, head, cmode = SUP[method]
            tgt = qq[:, ck] if tgt_kind == "cur" else qq[:, -1:].expand(-1, len(ck), -1)
            if head == "shared":
                logit = risk_both(model.risk, z[:, ck])
            else:
                ctx = model.context(o) if cmode == "suffix" else torch.zeros(*z.shape[:2], model.ctx.hidden_size, device=dev)
                zin = torch.zeros_like(z[:, ck]) if head == "ctxonly" else z[:, ck]     # ctxonly: decoder sees no memory
                logit = risk_both(model.hind, torch.cat([zin, ctx[:, ck]], -1))
            l_aux = F.binary_cross_entropy_with_logits(logit, tgt); loss = loss + lam * l_aux; logs["aux"] = l_aux.item()
            if it % 500 == 0:   # gradient norms of base vs weighted aux loss at the recurrent states
                g_b = torch.autograd.grad(loss_safe, z, retain_graph=True)[0].norm().item()
                g_a = torch.autograd.grad(lam * l_aux, z, retain_graph=True, allow_unused=True)[0]
                logs.update(gnorm_base=g_b, gnorm_aux=0.0 if g_a is None else g_a.norm().item())
        if method in AUX:
            wi, wp = AUX[method]
            ctx = model.context(o) if ctx_mode == "suffix" else torch.zeros(*z.shape[:2], model.ctx.hidden_size, device=dev)
            hs = torch.sigmoid(risk_both(model.hind, torch.cat([z[:, ck], ctx[:, ck]], -1)))   # (2B,|C|,2)
            tgt = qq[:, -1:].expand_as(hs)                                                     # future risk q_T
            if wi:
                e = hs - tgt
                if method == "b4c":     # mechanism control: individual loss with batch-mean error removed
                    e = e - e.mean(0, keepdim=True)
                l_ind = (e ** 2).mean(); loss = loss + lam * l_ind; logs["ind"] = l_ind.item()
            if wp:
                hs2, tg2 = hs.view(batch, 2, *hs.shape[1:]), tgt.reshape(batch, 2, *tgt.shape[1:])
                if method == "hsdl_rp":  # control: random re-pairing (B member from another group, unmatched suffix)
                    perm = torch.roll(torch.arange(batch, device=dev), 1)
                    hs2 = torch.stack([hs2[:, 0], hs2[perm, 1]], 1); tg2 = torch.stack([tg2[:, 0], tg2[perm, 1]], 1)
                d_S, d_T = hs2[:, 0] - hs2[:, 1], tg2[:, 0] - tg2[:, 1]
                l_pair = ((d_T - d_S) ** 2).mean(); loss = loss + lam * l_pair; logs["pair"] = l_pair.item()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 0.01)
        if it % 500 == 0 or it == steps - 1:
            logs = dict(logs); logs.update(it=it, t=round(time.time() - t0, 1)); hist.append(logs)
            if log: print(json.dumps(logs), file=log, flush=True)
        if wandb.run is not None and it % 100 == 0:
            wandb.log({f"train/{k}": v for k, v in logs.items() if k not in ("it", "t")} | {"train/step": it})
    model.train_time = time.time() - t0
    model.hist = hist
    return model


def count(mods):
    return sum(p.numel() for m in mods for p in m.parameters())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True); ap.add_argument("--mode", default="hidden_near")
    ap.add_argument("--D", type=int, default=20); ap.add_argument("--p", type=float, default=0.2)
    ap.add_argument("--H", type=int, default=32); ap.add_argument("--W", type=int, default=0)
    ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--out", default="exp/hsdl/e1")
    ap.add_argument("--ctx", default="suffix", choices=["suffix", "zero"])
    ap.add_argument("--ck", default="all", choices=["all", "early", "late"])
    ap.add_argument("--stage", default="E1", help="experiment label shown in W&B, e.g. E1, lambda-select")
    a = ap.parse_args()
    tag = f"{a.method}_{a.mode}_D{a.D}_p{a.p}_H{a.H}_W{a.W}_lam{a.lam}_ctx{a.ctx}" + ("" if a.ck == "all" else f"_ck{a.ck}") + f"_s{a.seed}"
    if os.path.exists(f"{a.out}/{tag}/metrics.json"):
        print(tag, "already done, skipped"); raise SystemExit
    os.makedirs(f"{a.out}/{tag}", exist_ok=True)
    bptt = "full BPTT" if a.W <= 0 else f"truncated BPTT W={a.W}"
    extra = ("" if a.ctx == "suffix" or a.method in SUP else " | no future context") + ("" if a.ck == "all" else f" | {a.ck} checkpoint only")
    setting = f"{a.mode} | D={a.D} p={a.p} H={a.H} | {bptt}{extra}"
    wandb.init(project=os.environ.get("WANDB_PROJECT", "SafetyRL"), entity=os.environ.get("WANDB_ENTITY"),
               mode=os.environ.get("WANDB_MODE", "online"),
               name=f"{a.stage} | {LABEL[a.method]} | {setting} | λ={a.lam:g} | seed {a.seed}",
               group=f"{a.stage} | {LABEL[a.method]} | {setting}"[:128],
               tags=["hsdl", a.stage, a.method, a.mode, "fullBPTT" if a.W <= 0 else f"W{a.W}", f"ctx-{a.ctx}"],
               config=dict(vars(a), method_label=LABEL[a.method]), dir=f"{a.out}/{tag}")
    with open(f"{a.out}/{tag}/train.log", "w") as f:
        m = train(a.method, a.mode, a.D, 3, a.p, a.H, a.W, a.lam, a.seed, a.steps, log=f, ctx_mode=a.ctx, ck_mode=a.ck)
    torch.save(m.state_dict(), f"{a.out}/{tag}/model.pt")
    cfg = dict(vars(a), train_time=m.train_time, deploy_params=count(m.deployable()),
               train_only_params=count([m.ctx, m.hind]), dyn_params=count([m.enc.zsa_net]))
    json.dump(cfg, open(f"{a.out}/{tag}/config.json", "w"))
    from pilot.hsdl.eval import evaluate
    res = evaluate(m, cfg, next(m.parameters()).device)
    json.dump(dict(config=cfg, hist=m.hist, **res), open(f"{a.out}/{tag}/metrics.json", "w"))
    for probe in [k for k in ("linear", "mlp", "linear_T", "mlp_T", "head") if k in res]:
        wandb.run.summary.update({f"{probe}/{k}": v for k, v in res[probe].items() if isinstance(v, float)})
    ret = res["linear"]["retention"]
    wandb.log({"linear/retention_curve": wandb.plot.line(
        wandb.Table(data=[[t, v] for t, v in enumerate(ret)], columns=["time step", "risk MSE (recoverable hazards)"]),
        "time step", "risk MSE (recoverable hazards)", title="Retention: linear-probe risk MSE vs time")})
    wandb.run.summary.update({k: v for k, v in cfg.items() if k in ("train_time", "deploy_params", "train_only_params", "dyn_params")}
                             | {"latency_ms_per_episode": res["latency_ms_per_episode"]})
    wandb.finish()
    print(tag, {k: round(res["linear"][k], 4) for k in ("mse", "mse_haz", "dist_err", "false_safe")})
