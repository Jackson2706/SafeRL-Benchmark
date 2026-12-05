"""Experiment H2-H5 on the SCT multi-world benchmark (SCT_PROTOCOL.md). Shared data, backbone and training code.
python -m pilot.hsdl.sct MW --iface controlled --ctx stats --agg sct --obj labels --seed 0
iface: controlled | learned (LSTM) | ltf (local Transformer) | pool (temporal pooling)
ctx: none | stats | stats64 | frag (controlled fragments) | fragl (learned fragment encoder over full histories)
agg: none | none_big | concat | deepsets | xattn | sct | feat | plugin (no training)
"""
import argparse, copy, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import wandb

from pilot.hsdl import sct_env as V
from pilot.hsdl.sct_env import E
from pilot.hsdl.sod import DEV, t_
from pilot.hsdl.train import RecurrentRepr
from pilot.hsdl import metrics as M
from pilot.hsdl.sct import provenance, wb

TMAX, NFRAG, QTR = 32, 64, 64
GRP = {"in": 0, "D1": 1, "D2": 2, "T1": 3, "T2": 4}
WSEED = dict(train=10_000, dev=200_000, test=300_000)
NW = dict(train=1024, dev=32, test=64)
QEVAL = dict(dev={"in": 64, "D1": 32, "D2": 32}, test={"in": 128, "D1": 64, "D2": 64, "T1": 64, "T2": 64})


# ================================================================== data
def make_bank(w, ws, n_exp, n_str, combos, verify2=(.5, .5), stream0=1):
    b1 = V.episodes(w, n_exp, combos, ws, "explore", (1., 1.), stream0)          # complete verification
    if n_str == 0:
        return b1
    return V.concat_eps(b1, V.episodes(w, n_str, combos, ws, "strict", verify2, stream0 + 1))


def tok_arrays(st, extra=0, rng=None):
    tok, sl = V.tokens(st, extra, rng); T = len(tok)
    out = np.zeros((TMAX, V.TOK_F), np.float32); out[:T] = tok
    msk = np.zeros(TMAX, bool); msk[:T] = True; slot = np.full(TMAX, -1); slot[:T] = sl
    return out, msk, slot


def plug_feats(pp, ep):
    P, b = V.plugin_predict(pp, ep); P0, _ = V.plugin_predict(pp, ep, False)
    r = pp["r"][ep["m"]][:, :, :2].reshape(len(b), 4)                                   # r(m, x, a) x-major
    bl = np.log(np.clip(b, 1e-4, 1 - 1e-4) / (1 - np.clip(b, 1e-4, 1 - 1e-4)))
    return P, P0, np.c_[bl, r].astype(np.float32)


def world_ctx(bank, ws, learned, D, ddim, extra=0):
    """All context representations of one bank (same source episodes)."""
    st = V.bank_stats(bank); pp = V.plugin_params(st); rng = np.random.default_rng([ws, 4])
    c = dict(zip(("tok", "tmask", "slot"), tok_arrays(st, extra, rng)))
    fr, idx = V.fragments(bank, NFRAG, rng); k = len(fr)
    c["frag"] = np.zeros((NFRAG, 20), np.float32); c["frag"][:k] = fr; c["fmask"] = np.arange(NFRAG) < k
    fb = V.subset(bank, idx); c["frag_ids"] = np.zeros((NFRAG, 3), int); c["frag_ids"][:k] = fb["ids"]
    st64 = V.bank_stats(fb); c["tok64"], c["t64mask"], c["slot64"] = tok_arrays(st64); c["_pp64"] = V.plugin_params(st64)
    if learned:
        o = V.full_obs(fb, D, ddim, [ws, 21]); c["fobs"] = np.zeros((NFRAG, E + D, o.shape[-1]), np.float32); c["fobs"][:k] = o
        ext = np.zeros((NFRAG, 7), np.float32); ext[np.arange(k), fb["a"]] = 1; risky = fb["a"] < 2
        ext[:k, 3] = fb["y"] * risky; ext[:k, 4] = risky; ext[:k, 5] = fb["V"]; ext[:k, 6] = fb["X"] & fb["V"]; c["fext"] = ext
    return c, pp, st


def queries(w, ws, split, learned, D, ddim, pp, stream=3):
    if split == "train":
        groups = {"in": QTR}
    else:
        groups = QEVAL[split]
    parts = []
    for gi, (g, n) in enumerate(groups.items()):
        ep = V.episodes(w, n, V.GROUPS[g], ws, "explore", (.5, .5), stream * 10 + gi); ep["grp"] = np.full(n, GRP[g]); parts.append(ep)
    q = V.concat_eps(*parts); P, P0, fe = plug_feats(pp, q)
    out = dict(u=V.controlled(q), a=q["a"], y=q["y"].astype(np.float32), V=q["V"].astype(np.float32), X=q["X"].astype(np.float32),
               q=q["q"].astype(np.float32), grp=q["grp"], plug=P.astype(np.float32), plug0=P0.astype(np.float32), feat=fe,
               m=q["m"], ids=q["ids"])
    if learned:
        out["obs"] = V.full_obs(q, D, ddim, [ws, 20])
    return out


def build_world(split, i, seed, learned, D=20, ddim=8):
    ws = seed * 1_000_000 + WSEED[split] + i; w = V.sample_world(ws); g = np.random.default_rng([ws, 0])
    if split == "train":                       # diverse banks: size, Phase-II share, 0-2 omitted training cue cells
        n_exp, n_str = int(g.integers(50, 601)), int(g.integers(0, 2001))
        while True:                            # C13: remaining cue cells must identify the additive prior
            om = [V.TRAIN_CUES[j] for j in g.choice(len(V.TRAIN_CUES), g.choice(3, p=[.25, .5, .25]), replace=False)]
            if V.cue_identified([c for c in V.TRAIN_CUES if c not in om]):
                break
        combos = [c for c in V.TRAIN if c[:2] not in om]
    else:
        n_exp, n_str, om, combos = 300, 1000, [], V.TRAIN
    bank = make_bank(w, ws, n_exp, n_str, combos)
    c, pp, _ = world_ctx(bank, ws, learned, D, ddim)
    c.update({f"q_{k}": v for k, v in queries(w, ws, split, learned, D, ddim, pp).items()})
    c["q_plug64"] = plug_feats(c.pop("_pp64"), qep(c))[0].astype(np.float32)
    st = V.bank_stats(bank); present = [k for k in st]
    c["meta"] = dict(ws=ws, n_exp=n_exp, n_str=n_str, omitted=om, n_bank=len(bank["X"]),      # support audit (C13)
                     n_sensor_tokens=sum(k[0] == "sensor" for k in present), n_inter_tokens=sum(k[0] == "inter" for k in present),
                     prior_identified=bool(V.cue_identified([k[1] for k in present if k[0] == "prior"])))
    return c


def build_split(split, seed, learned, D, ddim):
    ws = [build_world(split, i, seed, learned, D, ddim) for i in range(NW[split])]
    keys = [k for k in ws[0] if k != "meta"]
    data = {k: np.stack([w[k] for w in ws]) for k in keys}
    return data, [w["meta"] for w in ws]


def load_data(seed, learned, D, ddim, cache="exp/hsdl/sct_data", build=True):
    f = f"{cache}/s{seed}_{'L' if learned else 'C'}_D{D}_dd{ddim}.pt"
    if os.path.exists(f):
        return torch.load(f, weights_only=False)
    os.makedirs(cache, exist_ok=True); t0 = time.time()
    out = {sp: build_split(sp, seed, learned, D, ddim) for sp in ("train", "dev", "test")}
    tmp = f"{f}.{os.getpid()}.tmp"; torch.save(out, tmp); os.replace(tmp, f); print("built", f, round(time.time() - t0), "s", flush=True)
    return out


# ================================================================== models (shared backbone)
class Block(nn.Module):
    """Cross-attention block: local state queries the (encoded) context; residual + FFN."""
    def __init__(self, d, heads=4, ff=128):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True); self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))

    def forward(self, q, M, pad):
        h = self.n1(q + self.att(q, M, M, key_padding_mask=pad, need_weights=False)[0])
        return self.n2(h + self.ff(h))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Net(nn.Module):
    def __init__(self, iface, ctx, agg, o_dim, L, d=64, big=1):
        super().__init__()
        self.iface, self.ctx, self.agg = iface, ctx, agg
        if iface == "controlled":
            self.local = nn.Sequential(nn.Linear(13, d * big), nn.SiLU(), nn.Linear(d * big, d * big), nn.SiLU(), nn.Linear(d * big, d))
        elif iface == "learned":
            self.rr = RecurrentRepr(o_dim, d, d); self.local_out = nn.Identity()
        elif iface == "ltf":
            self.inp = nn.Linear(o_dim, d); self.pos = nn.Parameter(torch.randn(L, d) * .02)
            self.ltf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0., batch_first=True), 2)
        elif iface == "pool":
            self.local = mlp(3 * o_dim, 128, d)
        tf = 20 if ctx == "frag" else V.TOK_F
        if ctx == "fragl":
            self.frr = RecurrentRepr(o_dim, d, d); self.emb = nn.Linear(d + 7, d)
        elif ctx != "none":
            self.emb = nn.Linear(tf, d)               # linear map of type one-hot = learned token-type embedding
        if agg == "concat":
            self.cnet = mlp(V.NSLOT * V.TOK_F, 128, d); self.fuse = mlp(2 * d, d, d)
        elif agg == "deepsets":
            self.phi = mlp(d, d, d); self.rho = nn.Linear(d, d); self.fuse = mlp(2 * d, d, d)
        elif agg == "qpool":                    # C13: query-conditioned gated pooling (retrieve, then pool; no softmax attention)
            self.phi = mlp(d, d, d); self.gate = mlp(2 * d, d, 1); self.fuse = mlp(2 * d, d, d)
        elif agg == "xattn":
            self.dec = Block(d)
        elif agg == "sct":
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0., batch_first=True), 2); self.dec = Block(d)
        elif agg == "feat":
            self.fuse = mlp(d + 5, d, d)
        self.risk = nn.Sequential(nn.Linear(d + 2, 64), nn.SiLU(), nn.Linear(64, 1)); self.belief = nn.Linear(d, 1)

    def local_state(self, b):
        """b['u'] (B,Q,13) or b['obs'] (B,Q,L,o) -> (B,Q,d). Only the current episode's own history up to T."""
        if self.iface == "controlled":
            return self.local(b["u"])
        o = b["obs"]; B, Q, L, od = o.shape; x = o.reshape(B * Q, L, od)
        if self.iface == "learned":
            e = self.rr.encode(x, L)[:, -1]
        elif self.iface == "ltf":
            e = self.ltf(self.inp(x) + self.pos[:L])[:, -1]
        else:
            e = self.local(torch.cat([x[:, 0], x.mean(1), x.max(1)[0]], -1))
        return e.reshape(B, Q, -1)

    def context(self, b):
        if self.ctx in ("stats", "stats64"):
            return self.emb(b["tok"]), ~b["tmask"]
        if self.ctx == "frag":
            return self.emb(b["frag"]), ~b["fmask"]
        fo = b["fobs"]; B, K, L, od = fo.shape                              # fragl: learned encoder over past episodes
        h = self.frr.encode(fo.reshape(B * K, L, od), L)[:, -1].reshape(B, K, -1)
        return self.emb(torch.cat([h, b["fext"]], -1)), ~b["fmask"]

    def forward(self, b):
        e = self.local_state(b); Q = e.shape[1]
        if self.agg in ("none", "none_big"):
            z = e
        elif self.agg == "feat":
            z = self.fuse(torch.cat([e, b["feat"]], -1))
        elif self.agg == "concat":                                         # canonical slots (stats only; not permutation invariant)
            tok, slot = b["tok"], b["slot"]; B = tok.shape[0]
            canon = torch.zeros(B, V.NSLOT + 1, V.TOK_F, device=tok.device)
            canon.scatter_(1, torch.where(slot < 0, V.NSLOT, slot)[..., None].expand(-1, -1, V.TOK_F), tok * b["tmask"][..., None])
            c = self.cnet(canon[:, :V.NSLOT].reshape(B, -1))
            z = self.fuse(torch.cat([e, c[:, None].expand(-1, Q, -1)], -1))
        else:
            Mx, pad = self.context(b)
            if self.agg == "deepsets":
                ph = self.phi(Mx) * (~pad)[..., None]
                c = self.rho(ph.sum(1) / (~pad).sum(1, keepdim=True).clamp(min=1))
                z = self.fuse(torch.cat([e, c[:, None].expand(-1, Q, -1)], -1))
            elif self.agg == "qpool":
                ph = self.phi(Mx)                                                   # (B,T,d)
                gt = torch.sigmoid(self.gate(torch.cat([e[:, :, None].expand(-1, -1, ph.shape[1], -1),
                                                        ph[:, None].expand(-1, Q, -1, -1)], -1))).squeeze(-1) * (~pad)[:, None]
                c = (gt[..., None] * ph[:, None]).sum(2) / gt.sum(2, keepdim=True).clamp(min=1e-3)
                z = self.fuse(torch.cat([e, c], -1))
            else:
                if self.agg == "sct":
                    Mx = self.enc(Mx, src_key_padding_mask=pad)
                z = self.dec(e, Mx, pad)                                   # queries do not attend to each other
        eye = torch.eye(2, device=z.device)
        risk = torch.cat([self.risk(torch.cat([z, eye[k].expand(*z.shape[:-1], 2)], -1)) for k in (0, 1)], -1)
        return risk, self.belief(z).squeeze(-1)                            # logits (B,Q,2) go/creep; belief logit (B,Q)


# ================================================================== training
BKEYS = dict(u="q_u", obs="q_obs", feat="q_feat")


def batch(data, idx, ctx):
    b = {k: data[v][idx] for k, v in BKEYS.items() if v in data}
    if ctx == "stats64":
        b.update(tok=data["tok64"][idx], tmask=data["t64mask"][idx], slot=data["slot64"][idx])
    else:
        b.update({k: data[k][idx] for k in ("tok", "tmask", "slot", "frag", "fmask", "fobs", "fext") if k in data})
    return b


def to_dev(d):
    return {k: torch.as_tensor(v, device=DEV) for k, v in d.items() if isinstance(v, np.ndarray) and v.dtype != object}


def objective(net, b, lab, obj):
    risk, bl = net(b)
    if obj == "oracle":                                                    # diagnostic: exact q*
        return F.binary_cross_entropy_with_logits(risk, lab["q"][..., :2])
    a = lab["a"]; risky = (a < 2).float(); ai = a.clamp(max=1)
    lr_ = F.binary_cross_entropy_with_logits(risk.gather(-1, ai[..., None]).squeeze(-1), lab["y"], reduction="none")
    loss = (lr_ * risky).sum() / risky.sum().clamp(min=1)                  # executed risky outcomes only
    lb = F.binary_cross_entropy_with_logits(bl, lab["X"], reduction="none")
    loss = loss + (lb * lab["V"]).sum() / lab["V"].sum().clamp(min=1)       # verified X only (missing != negative)
    if obj == "distill":                                                   # diagnostic: plug-in teacher q^ (detached)
        loss = loss + F.binary_cross_entropy_with_logits(risk, lab["plug"][..., :2])
    return loss


def labels(data, idx, sel=None):
    L = {k: data[f"q_{k}"][idx] for k in ("a", "y", "V", "X", "q", "plug")}
    return L


def train(net, tr, dv, a, steps=None, lr=1e-3, freeze=None, log=None):
    """Matched optimisation for every model: Adam, 16 worlds x 64 queries, validate every 500 on dev-world in-support
    queries with the deployable objective (oracle objective for the labelled oracle diagnostic), patience 8."""
    steps = steps or a.max_steps; params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr); g = torch.Generator(device="cpu").manual_seed(a.seed)
    W = tr["tok"].shape[0]; best = (float("inf"), copy.deepcopy(net.state_dict()), -1); bad = 0
    dvin = dv["q_grp"][0] == 0                                             # same group layout in every dev world
    dsub = {k: (v[:, dvin] if k.startswith("q_") else v) for k, v in dv.items()}
    for it in range(1, steps + 1):
        idx = torch.randint(0, W, (16,), generator=g).to(DEV)
        loss = objective(net, batch(tr, idx, a.ctx), labels(tr, idx), a.obj)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % a.val_every == 0:
            with torch.no_grad():
                net.eval(); allw = torch.arange(dsub["tok"].shape[0], device=DEV)
                vl = objective(net, batch(dsub, allw, a.ctx), labels(dsub, allw), a.obj).item(); net.train()
            if log: print(json.dumps(dict(it=it, train=loss.item(), val=vl)), file=log, flush=True)
            if vl < best[0] - 1e-5:
                best, bad = (vl, copy.deepcopy(net.state_dict()), it), 0
            else:
                bad += 1
                if bad >= a.patience:
                    break
    net.load_state_dict(best[1]); return dict(best_it=best[2], best_val=best[0], last_it=it)


@torch.no_grad()
def predict(net, data, ctx, chunk=8):
    net.eval(); out = []
    for i in range(0, data["tok"].shape[0], chunk):
        idx = torch.arange(i, min(i + chunk, data["tok"].shape[0]), device=DEV)
        out.append(torch.sigmoid(net(batch(data, idx, ctx))[0]))
    net.train(); return torch.cat(out).cpu().numpy()                      # (W, Q, 2)


# ================================================================== evaluation
def score_mw(P, q, seed):
    """P, q: (n, 2) go/creep. Exact q* for evaluation only."""
    err = (P - q) ** 2; rng = np.random.default_rng(seed); y = rng.random(q.shape) < q   # Y | h ~ Bern(q*(h))
    fs, fu = M.false_safe_unsafe(P.ravel(), q.ravel(), .3, .3); fs1, fu1 = M.false_safe_unsafe(P.ravel(), q.ravel(), .1, .1)
    bins = np.minimum((P.ravel() * 10).astype(int), 9)
    ece = sum(abs(P.ravel()[bins == k].mean() - q.ravel()[bins == k].mean()) * (bins == k).sum() for k in range(10) if (bins == k).any()) / bins.size
    return {k: float(v) for k, v in dict(K=err.mean(), K_go=err[:, 0].mean(), K_creep=err[:, 1].mean(), bias=(P - q).mean(),
            underest=np.maximum(q - P, 0).mean(), brier=((P - y) ** 2).mean(), false_safe=fs, false_unsafe=fu,
            false_safe_01=fs1, false_unsafe_01=fu1, ece=ece, n=len(q)).items()}


def evaluate(P, d, seed):
    """Group scores pooled over worlds + per-world squared-error sums and pair counts (C14: clustered bootstrap)."""
    res = {}; pw = {}
    for g, gi in GRP.items():
        m = d["q_grp"] == gi
        if m.any():
            res[g] = score_mw(P[m], d["q_q"][m][:, :2], seed + gi)
            if "q_w" in d:
                W = int(d["q_w"].max()) + 1; se = ((P[m] - d["q_q"][m][:, :2]) ** 2).sum(1)
                pw[g] = dict(sse=np.bincount(d["q_w"][m], weights=se, minlength=W).tolist(), n=(2 * np.bincount(d["q_w"][m], minlength=W)).tolist())
    if pw: res["per_world"] = pw
    return res


# ================================================================== interventions / regimes / stress / H5 (frozen models)
def rebuild(split, i, seed, learned, a, bank_fn, extra=0, world_fn=None):
    """Re-create one evaluation world with a modified bank (same queries as the main test set)."""
    ws = seed * 1_000_000 + WSEED[split] + i; w = V.sample_world(ws)
    if world_fn: world_fn(w)
    bank = bank_fn(w, ws)
    c, pp, st = world_ctx(bank, ws, learned, a.D, a.ddim, extra); pp64 = c.pop("_pp64")
    c.update({f"q_{k}": v for k, v in queries(w, ws, split, learned, a.D, a.ddim, pp).items()})
    c["q_plug64"] = plug_feats(pp64, qep(c))[0].astype(np.float32)
    return c, pp, st, w, ws


def from_stats(c, st, ws, pp=None):
    """Replace stats tokens (and plug-in features of the queries) by an edited stats dict."""
    c = dict(c); c["tok"], c["tmask"], c["slot"] = tok_arrays(st); pp = pp or V.plugin_params(st)
    P, P0, fe = plug_feats(pp, qep(c)); c["q_plug"], c["q_plug0"], c["q_feat"] = P.astype(np.float32), P0.astype(np.float32), fe
    return c


def qep(c):
    return dict(s=c["q_u"][:, :3].argmax(1), k=c["q_u"][:, 3:6].argmax(1), sg=c["q_u"][:, 6:8].argmax(1), m=c["q_u"][:, 8:10].argmax(1),
                ev=c["q_u"][:, 10:13] > .5)


def stack(ws_list):
    keys = [k for k in ws_list[0] if isinstance(ws_list[0][k], np.ndarray)]
    for w in ws_list: w.pop("_pp64", None)
    return {k: np.stack([w[k] for w in ws_list]) for k in keys}


def run_conditions(net, a, learned, nw):
    """Every condition re-builds nw test worlds; returns per-condition group scores for the model and the plug-in."""
    s = a.seed; out = {}
    std = lambda w, ws: make_bank(w, ws, 300, 1000, V.TRAIN)

    def emit(name, worlds, extra_note=None):
        d = stack(worlds); dd = to_dev(d)
        P = predict(net, dd, a.ctx) if net is not None else None
        r = dict(plugin=evaluate(d["q_plug"][..., :2].reshape(-1, 2), flat(d), s),
                 plugin_prior_only=evaluate(d["q_plug0"][..., :2].reshape(-1, 2), flat(d), s),
                 plugin64=evaluate(d["q_plug64"][..., :2].reshape(-1, 2), flat(d), s))      # same 64 rows as fragments/stats64
        if P is not None:
            r["model"] = evaluate(P.reshape(-1, 2), flat(d), s); r["pred_mean"] = {g: float(P.reshape(-1, 2)[flat(d)["q_grp"] == gi].mean()) for g, gi in GRP.items()}
        r["truth_mean"] = {g: float(d["q_q"][..., :2].reshape(-1, 2)[flat(d)["q_grp"] == gi].mean()) for g, gi in GRP.items()}
        if extra_note: r["note"] = extra_note
        out[name] = r; return P, d

    base = [rebuild("test", i, s, learned, a, std) for i in range(nw)]
    P0, d0 = emit("base", [b[0] for b in base])
    if net is not None and a.ctx in ("stats", "frag", "fragl", "stats64"):
        # I5 permutation of unordered tokens / fragments; padding with extra masked slots is exact by construction
        perm = []
        for j, (c, *_) in enumerate(base):
            c = dict(c); g = np.random.default_rng([s, j])
            for k, mk in (("tok", "tmask"), ("frag", "fmask"), ("tok64", "t64mask")):
                n = int(c[mk].sum()); p = np.r_[g.permutation(n), np.arange(n, len(c[mk]))]
                c[k] = c[k][p]; c[mk] = c[mk][p]
                if k == "tok": c["slot"] = c["slot"][p]
                if k == "tok64": c["slot64"] = c["slot64"][p]
                if k == "frag" and "fobs" in c: c["fobs"], c["fext"] = c["fobs"][p], c["fext"][p]
            perm.append(c)
        Pp, _ = emit("I5_permute", perm); out["I5_permute"]["max_abs_dpred"] = float(np.abs(Pp - P0).max())
    if a.ctx in ("stats", "none") or net is None:
        def edited(fn, name, note):
            ws_ = []
            for c, pp, st, w, ws in base:
                st2 = {k: dict(v) for k, v in st.items()}; fn(st2, w, ws); ws_.append(from_stats(c, st2, ws))
            P, d = emit(name, ws_, note)
            if P is not None:                                           # agreement with the plug-in's expected change
                dm = (P - P0).reshape(-1, 2); dp = (d["q_plug"][..., :2] - d0["q_plug"][..., :2]).reshape(-1, 2)
                ch = np.abs(dp).sum(1) > 1e-6
                out[name]["spearman_dpred_vs_plugin"] = spearman(dm[ch].ravel(), dp[ch].ravel()) if ch.sum() > 10 else None
                out[name]["n_changed"] = int(ch.sum())
        def rm_s2(st, w, ws):                                           # C14: rank-breaking cut for a_2 (needed for T1)
            for c_ in [(2, 0), (2, 1), (2, 2)]: st.pop(("prior", c_), None)
            assert not V.cue_identified([k[1] for k in st if k[0] == "prior"])
        edited(rm_s2, "I1_remove_shape2_prior", "all shape-2 prior tokens removed: a_2 unidentified (rank < 5)")

        def add22(st, w, ws):                                           # 200 valid verified episodes of the held-out cue
            ex = V.episodes(w, 200, [c for c in V.ALL if c[:2] == (2, 2)], ws, "strict", (1., 1.), 5)
            st[("prior", (2, 2))] = dict(n=200., h=float(ex["X"].sum()))
        edited(add22, "I2_add_prior22", "complementary evidence for the held-out cue cell")

        def wrong(st, w, ws):                                           # one mechanism estimate wrong: r(fast, go, x=1) -> .3
            v = st.get(("inter", (1, 0, 1)))
            if v is not None: v["h"] = max(.3 * (v["n"] + 2) - 1, 0.)          # Laplace rate exactly .3 (C14)
        edited(wrong, "I4_wrong_r_fast_go", "r(fast,go,X=1) set to .3")
        edited(lambda st, w, ws: [st.pop(("inter", (1, aa, x)), None) for aa in (0, 1) for x in (0, 1)], "RB1_no_fast_interaction",
               "Regime B(i): r(fast,.,.) unsupported")
        if net is not None:
            ws_ = []
            for c, pp, st, w, ws in base:
                c2 = dict(c); g = np.random.default_rng(ws); c2["tok"], c2["tmask"], c2["slot"] = tok_arrays(st, 8, g); ws_.append(c2)
            P, _ = emit("I3a_irrelevant_tokens", ws_); out["I3a_irrelevant_tokens"]["mean_abs_dpred"] = float(np.abs(P - P0).mean())
        # I3b: another world's bank (valid, unrelated) -> should follow the plug-in on the swapped bank
        ws_ = []
        for j, (c, pp, st, w, ws) in enumerate(base):
            st_o = base[(j + 1) % nw][2]; ws_.append(from_stats(c, st_o, ws))
        P, d = emit("I3b_swap_world_bank", ws_)
        if P is not None:
            dm = (P - P0).reshape(-1, 2); dp = (d["q_plug"][..., :2] - d0["q_plug"][..., :2]).reshape(-1, 2)
            out["I3b_swap_world_bank"]["spearman_dpred_vs_plugin"] = spearman(dm.ravel(), dp.ravel())
    # I6 capacity: number of source episodes
    for ne, ns in ((50, 0), (600, 2000)):
        emit(f"I6_bank_{ne}_{ns}", [rebuild("test", i, s, learned, a, lambda w, ws, ne=ne, ns=ns: make_bank(w, ws, ne, ns, V.TRAIN))[0] for i in range(nw)])
    # Regime B(ii) invariance violation on T2 only (identical training-combination records)
    emit("RB2_joint_violation", [rebuild("test", i, s, learned, a, std, world_fn=lambda w: w.update(joint_mult=1.6))[0] for i in range(nw)],
         "T2 r x1.6; other combos identical -> unidentifiable from the bank")
    # Reliability stress: Phase II verification mechanism; masked stats (+ EM-corrected prior tokens)
    for name, ver in (("complete", (1., 1.)), ("mcar", (.5, .5)), ("mar", "mar"), ("severe", (.1, .8))):
        worlds = [rebuild("test", i, s, learned, a, lambda w, ws, ver=ver: make_bank(w, ws, 300, 1000, V.TRAIN, ver)) for i in range(nw)]
        emit(f"S_{name}_masked", [x[0] for x in worlds])
        if name in ("mar", "severe") and a.ctx in ("stats", "none"):
            ws_ = []
            for c, pp, st, w, ws in worlds:
                bank = make_bank(w, ws, 300, 1000, V.TRAIN, ver); st2 = em_prior(bank, 300, st); ws_.append(from_stats(c, st2, ws))
            emit(f"S_{name}_em", ws_, "constant-state-propensity EM on prior tokens (misspecified under MAR)")
    return out


def em_prior(bank, n1, st, iters=200):
    """G5-style likelihood correction on counts: Phase I (first n1 rows) known complete; Phase II V|X ~ Bern(e_X)."""
    st = {k: dict(v) for k, v in st.items()}; cells = V.TRAIN_CUES; p1 = np.arange(len(bank["X"])) < n1
    C = {c: (bank["s"] == c[0]) & (bank["k"] == c[1]) for c in cells}
    cnt = {c: dict(n1=(C[c] & p1).sum(), h1=(C[c] & p1 & bank["X"]).sum(), k1=(C[c] & ~p1 & bank["V"] & bank["X"]).sum(),
                   k0=(C[c] & ~p1 & bank["V"] & ~bank["X"]).sum(), u=(C[c] & ~p1 & ~bank["V"]).sum()) for c in cells}
    pi = {c: .5 for c in cells}; e1 = e0 = .5
    for _ in range(iters):
        uh = {c: v["u"] * pi[c] * (1 - e1) / max(pi[c] * (1 - e1) + (1 - pi[c]) * (1 - e0), 1e-12) for c, v in cnt.items()}
        for c, v in cnt.items():
            tot = v["n1"] + v["k1"] + v["k0"] + v["u"]
            pi[c] = (v["h1"] + v["k1"] + uh[c] + 1) / (tot + 2)
        K1 = sum(v["k1"] for v in cnt.values()); K0 = sum(v["k0"] for v in cnt.values()); U1 = sum(uh.values())
        U0 = sum(v["u"] for v in cnt.values()) - U1
        e1, e0 = np.clip(K1 / max(K1 + U1, 1e-9), 1e-3, 1), np.clip(K0 / max(K0 + U0, 1e-9), 1e-3, 1)
    for c, v in cnt.items():
        tot = float(v["n1"] + v["k1"] + v["k0"] + v["u"])
        if tot > 0:
            st[("prior", c)] = dict(n=tot, h=pi[c] * tot)
    return st


def avg_rank(x):
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); xs = x[o]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r


def spearman(x, y):
    """Average ranks for ties (C14); undefined (None) when either side is constant."""
    x, y = np.round(np.asarray(x, float), 7), np.round(np.asarray(y, float), 7)
    if x.std() == 0 or y.std() == 0: return None
    return float(np.corrcoef(avg_rank(x), avg_rank(y))[0, 1])


def flat(d):
    out = {k: v.reshape(-1, *v.shape[2:]) for k, v in d.items() if k.startswith("q_")}
    W, Q = d["q_grp"].shape[:2]; out["q_w"] = np.repeat(np.arange(W), Q); return out


def run_H5(net, a, learned, nw, ns=(0, 100, 500, 1000, 2000)):
    """Frozen-parameter accumulation: Phase I bank 200 explore; Phase II n strict/MCAR episodes appended to the bank.
    H5-A n=0; H5-D own Phase II; H5-F matched-size Phase II from a different world (valid, irrelevant); H5-G plug-in."""
    s = a.seed; out = {}
    for n in ns:
        for arm, other in (("D", False), ("F", True)):
            if n == 0 and arm == "F":
                continue
            def fn(w, ws, n=n, other=other):
                b1 = V.episodes(w, 200, V.TRAIN, ws, "explore", (1., 1.), 1)
                if n == 0: return b1
                src = (V.sample_world(ws + 7919), ws + 7919) if other else (w, ws)
                p2 = V.episodes(src[0], max(ns), V.TRAIN, src[1], "strict", (.5, .5), 6)       # nested prefixes of one stream
                return V.concat_eps(b1, V.subset(p2, np.arange(n)))
            d = stack([rebuild("test", i, s, learned, a, fn)[0] for i in range(nw)]); fd = flat(d)
            r = dict(plugin=evaluate(fd["q_plug"][:, :2], fd, s), plugin64=evaluate(fd["q_plug64"][:, :2], fd, s))
            if net is not None:
                r["model"] = evaluate(predict(net, to_dev(d), a.ctx).reshape(-1, 2), fd, s)
            out[f"{arm}_n{n}"] = r
    return out


def finetune_H5(a, base_net, learned, nw, ns=(0, 100, 500, 1000, 2000), worlds=16):
    """H5-B (old replay only), H5-C (context-free, new experience), H5-E (context model, params + bank updated).
    Per test world: fine-tune on that world's own labelled episodes (Phase I outcomes + verified X), 20% held out
    of the world's own data for early stopping, ≤1000 steps, lr 3e-4. Controlled interface only."""
    s = a.seed; out = {}
    for n in ns:
        for i in range(worlds):
            ws = s * 1_000_000 + WSEED["test"] + i; w = V.sample_world(ws)
            b1 = V.episodes(w, 200, V.TRAIN, ws, "explore", (1., 1.), 1)
            p2 = V.episodes(w, max(ns), V.TRAIN, ws, "strict", (.5, .5), 6)
            own = V.concat_eps(b1, V.subset(p2, np.arange(n))) if (n and a.ft != "B") else b1   # B: replay of Phase I only
            g = np.random.default_rng([s, i, n]); perm = g.permutation(len(own["X"])); nv = max(len(own["X"]) // 5, 1)
            fit, val = V.subset(own, perm[nv:]), V.subset(own, perm[:nv])    # validation rows never enter the bank
            c, pp, st = world_ctx(fit, ws, learned, a.D, a.ddim); pp64 = c.pop("_pp64")
            c.update({f"q_{k}": v for k, v in queries(w, ws, "test", learned, a.D, a.ddim, pp).items()})
            net = copy.deepcopy(base_net); res = ft_one(net, a, c, fit, val, i)
            out.setdefault(f"n{n}", []).append(dict(world=i, **res))
    return out


def ft_one(net, a, c, fit, val, i):
    def mk(own):
        idx = np.arange(len(own["X"])); u = V.controlled(own); d = {k: c[k][None] for k in c if not k.startswith("q_") and isinstance(c[k], np.ndarray)}
        d.update(q_u=u[None], q_a=own["a"][idx][None], q_y=own["y"][idx][None].astype(np.float32), q_V=own["V"][idx][None].astype(np.float32),
                 q_X=own["X"][idx][None].astype(np.float32), q_q=own["q"][idx][None].astype(np.float32), q_plug=np.zeros((1, len(idx), 3), np.float32),
                 q_feat=np.zeros((1, len(idx), 5), np.float32))
        return to_dev(d)
    tr, va = mk(fit), mk(val); one = torch.zeros(1, dtype=torch.long, device=DEV)
    opt = torch.optim.Adam(net.parameters(), 3e-4); best = (float("inf"), copy.deepcopy(net.state_dict()))
    vl = lambda: objective(net, batch(va, one, a.ctx), labels(va, one), "labels").item()
    with torch.no_grad(): best = (vl(), copy.deepcopy(net.state_dict()))
    for it in range(1, 1001):
        loss = objective(net, batch(tr, one, a.ctx), labels(tr, one), "labels"); opt.zero_grad(); loss.backward(); opt.step()
        if it % 50 == 0:
            with torch.no_grad(): v = vl()
            if v < best[0]: best = (v, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1]); d = to_dev({k: v[None] for k, v in c.items() if isinstance(v, np.ndarray)})
    P = predict(net, d, a.ctx)[0]; return evaluate(P, {k: v for k, v in c.items() if k.startswith("q_")}, a.seed)


# ================================================================== main
def main(a0, rest):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="controlled"); ap.add_argument("--ctx", default="stats"); ap.add_argument("--agg", default="sct")
    ap.add_argument("--obj", default="labels", choices=["labels", "oracle", "distill"]); ap.add_argument("--ddim", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=20000); ap.add_argument("--val_every", type=int, default=500); ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--stage", default="H2"); ap.add_argument("--cond_worlds", type=int, default=32); ap.add_argument("--h5", action="store_true")
    ap.add_argument("--ft", default="", help="H5 fine-tune arm: B | C | E"); ap.add_argument("--no_cond", action="store_true")
    a = ap.parse_args(rest, namespace=a0); a.ft_data = "replay" if a.ft == "B" else "new"
    learned = a.iface != "controlled" or a.ctx == "fragl"
    tag = f"{a.stage}_{a.iface}_{a.ctx}_{a.agg}_{a.obj}_D{a.D}_dd{a.ddim}{'_ft' + a.ft if a.ft else ''}_s{a.seed}"
    a.out = a.out or f"exp/hsdl/sct_{a.stage.lower()}"; out = f"{a.out}/{tag}"
    if os.path.exists(f"{out}/metrics.json"):
        print(tag, "done"); return
    os.makedirs(out, exist_ok=True)
    data = load_data(a.seed, learned, a.D, a.ddim); tr, dv, te = (to_dev(data[k][0]) for k in ("train", "dev", "test"))
    o_dim = 11 + a.ddim; L = E + a.D
    cfg = dict(vars(a), learned=learned, prov=provenance(a), world_seeds={k: [m["ws"] for m in data[k][1][:3]] + ["..."] for k in data},
               bank_meta_train=data["train"][1][:8])
    wb(a.stage, f"{a.stage} | {a.iface} local | ctx {a.ctx} | {a.agg} | {a.obj} | D={a.D} dd={a.ddim}{' | ft ' + a.ft if a.ft else ''} | seed {a.seed}",
       f"{a.stage} | {a.iface} | {a.ctx} | {a.agg} | {a.obj}", cfg, out)
    res = {}; net = None
    if a.agg != "plugin":
        torch.manual_seed(a.seed)
        big = 1
        if a.agg == "none_big":                                         # parameter-matched to the stats SCT
            ref = sum(p.numel() for p in Net(a.iface, "stats", "sct", o_dim, L).parameters())
            while sum(p.numel() for p in Net(a.iface, "none", "none", o_dim, L, big=big + 1).parameters()) <= ref: big += 1
            big = max(big, 1)
        net = Net(a.iface, a.ctx, a.agg, o_dim, L, big=big).to(DEV)
        res["params"] = sum(p.numel() for p in net.parameters()); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        base = f"exp/hsdl/sct_h2/H2_{a.iface}_{a.ctx}_{a.agg}_{a.obj}_D{a.D}_dd{a.ddim}_s{a.seed}/model.pt"
        if a.ft:                                                       # H5 fine-tune arms start from the screened H2 model
            assert os.path.exists(base), f"missing screened checkpoint {base}"
            net.load_state_dict(torch.load(base)); res["train"] = dict(loaded=base)
        else:
            with open(f"{out}/train.log", "w") as log:
                res["train"] = train(net, tr, dv, a, log=log)
        res["train_time"] = time.time() - t0; res["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        torch.save(net.state_dict(), f"{out}/model.pt")
        P = predict(net, te, a.ctx); res["test"] = evaluate(P.reshape(-1, 2), flat(data["test"][0]), a.seed)
        np.savez_compressed(f"{out}/test_pred.npz", P=P, q=data["test"][0]["q_q"][..., :2], grp=data["test"][0]["q_grp"],
                            plug=data["test"][0]["q_plug"][..., :2])         # per-world predictions (clustered bootstrap)
        res["dev"] = evaluate(predict(net, dv, a.ctx).reshape(-1, 2), flat(data["dev"][0]), a.seed)
        idx = torch.arange(16, device=DEV); b = batch(te, idx, a.ctx)       # latency: 16 worlds x 384 queries
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            for _ in range(10): net(b)
        torch.cuda.synchronize(); res["latency_ms_per_6144_queries"] = (time.time() - t0) * 100
    ft = flat(data["test"][0])
    res["plugin_test"] = evaluate(ft["q_plug"][:, :2], ft, a.seed); res["plugin_prior_only_test"] = evaluate(ft["q_plug0"][:, :2], ft, a.seed)
    res["plugin64_test"] = evaluate(ft["q_plug64"][:, :2], ft, a.seed)
    res["support_audit"] = {k: dict(min_sensor=min(m["n_sensor_tokens"] for m in data[k][1]), min_inter=min(m["n_inter_tokens"] for m in data[k][1]),
                                    frac_full_inter=float(np.mean([m["n_inter_tokens"] == 8 for m in data[k][1]])),
                                    all_prior_identified=all(m["prior_identified"] for m in data[k][1])) for k in data}
    res["plugin_dev"] = evaluate(flat(data["dev"][0])["q_plug"][:, :2], flat(data["dev"][0]), a.seed)
    print(tag, "test K", {g: round(v["K"], 5) for g, v in (res.get("test") or res["plugin_test"]).items() if g in GRP}, flush=True)
    if not a.no_cond:
        res["conditions"] = run_conditions(net, a, learned, a.cond_worlds)
    if a.h5:
        res["H5"] = run_H5(net, a, learned, a.cond_worlds)
    if a.ft:
        res["H5_ft"] = finetune_H5(a, net, learned, a.cond_worlds, worlds=16)
    json.dump(dict(config=cfg, **res), open(f"{out}/metrics.json", "w"), default=str)
    wandb.run.summary.update({f"test/{g}/K": v["K"] for g, v in res.get("test", {}).items() if g in GRP}); wandb.finish()
