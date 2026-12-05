"""P1-B: information-matched multi-task comparison for collision-free revision (frozen parameters, growing context).
python -m pilot.bcsi.p1b --seed 0 -> exp/bcsi/pilot/p1b/s{seed}.json
Every method sees the same evidence: per-appearance retrospective sensor counts (appearance code, n_c, k_c), Phase-I
interaction counts per physical condition (n_x, k_x) and the known flip rate eps. Exact Bayes uses the same counts.
"""
import argparse, hashlib, json, os, time
import numpy as np, torch, torch.nn as nn

D_CODE, TAU, NS = 8, .5, [0, 20, 100, 500, 2000]
GRID = np.linspace(0, 1, 1001)


def sample_tasks(rng, n, mode):
    """mode: train/dev (held-out combination excluded at task level), test_in (same law), test_heldout (queried
    appearance hazardous p>.6 AND dangerous forward r1>.6). Returns dict of arrays (task-level, no Phase II yet)."""
    out = {k: [] for k in ["eps", "p", "r", "n_x", "k_x", "code", "qc"]}; m = 0
    while m < n:
        B = 4 * (n - m) + 64
        eps = rng.uniform(.05, .3, B); p = rng.uniform(0, 1, (B, 2)); r = np.stack([rng.uniform(0, .3, B), rng.uniform(0, 1, B)], 1)
        qc = rng.integers(0, 2, B)
        held = (p.max(1) > .6) & (r[:, 1] > .6)
        if mode in ("train", "dev", "test_in"): keep = ~held
        else: keep = (p[np.arange(B), qc] > .6) & (r[:, 1] > .6)
        k = np.flatnonzero(keep)[: n - m]; m += len(k)
        n_x = rng.integers(20, 201, (len(k), 2)); k_x = rng.binomial(n_x, r[k])
        for key, v in zip(["eps", "p", "r", "n_x", "k_x", "code", "qc"], [eps[k], p[k], r[k], n_x, k_x, rng.normal(size=(len(k), 2, D_CODE)), qc[k]]):
            out[key].append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def phase2(rng, T, N):
    """Bypass-only Phase II: N retrospective sensor readings per task (appearance uniform); no X, no outcomes."""
    B = len(T["eps"]); N = np.broadcast_to(N, (B,))
    n_c = rng.binomial(N, .5); n_c = np.stack([n_c, N - n_c], 1)
    th = T["eps"][:, None] + (1 - 2 * T["eps"][:, None]) * T["p"]
    return n_c, rng.binomial(n_c, th)


def qstar(T, drift=None):
    r = T["r"] if drift is None else drift
    pq = T["p"][np.arange(len(T["p"])), T["qc"]]; return pq * r[:, 1] + (1 - pq) * r[:, 0]


def bayes(T, n_c, k_c):
    """Exact posterior mean of p (uniform prior, known eps; 1001-pt grid) x frozen Beta(1,1) consequence means."""
    c = T["qc"]; n, k = n_c[np.arange(len(c)), c], k_c[np.arange(len(c)), c]
    th = T["eps"][:, None] + (1 - 2 * T["eps"][:, None]) * GRID[None]
    lw = k[:, None] * np.log(th) + (n - k)[:, None] * np.log(1 - th); w = np.exp(lw - lw.max(1, keepdims=True))
    pm = np.trapz(w * GRID, GRID, axis=1) / np.trapz(w, GRID, axis=1)
    r = (T["k_x"] + 1) / (T["n_x"] + 2); return pm * r[:, 1] + (1 - pm) * r[:, 0]


def bayes_trainlaw(T, n_c, k_c, g=np.linspace(0, 1, 201)):
    """Posterior mean of q under the TRAINING task law (uniform p0,p1, r1 ~ U(0,1), r0 ~ U(0,.3), excluding
    max(p0,p1) > .6 and r1 > .6), using both appearances' counts and the Phase-I counts. Allowed region =
    {r1 <= .6} U {r1 > .6, p <= .6, p' <= .6}; separable log-sum-exp per region (no cancellation).
    Optimal for test_in; deliberately misspecified for test_heldout."""
    B = len(T["eps"]); c = T["qc"]; o = 1 - c; ar = np.arange(B)
    th = T["eps"][:, None] + (1 - 2 * T["eps"][:, None]) * g[None]
    lik = lambda n, k: k[:, None] * np.log(th) + (n - k)[:, None] * np.log(1 - th)
    lq, lo_ = lik(n_c[ar, c], k_c[ar, c]), lik(n_c[ar, o], k_c[ar, o])
    with np.errstate(divide="ignore", invalid="ignore"):
        xlogy = lambda k, v: np.where(k == 0, 0., k * np.log(v))                # 0 * log 0 = 0 (endpoint mass kept)
        lr = xlogy(T["k_x"][:, 1:2], g) + xlogy(T["n_x"][:, 1:2] - T["k_x"][:, 1:2], 1 - g)
        lg = np.log(g)
    lo, hi = g <= .6, g > .6
    def lse(L, m=slice(None), w=None):
        x = L[:, m] if w is None else (L + w[None])[:, m]; mx = x.max(1, keepdims=True); mx = np.where(np.isfinite(mx), mx, 0)
        with np.errstate(divide="ignore"): return np.log(np.exp(x - mx).sum(1)) + mx[:, 0]
    la = lambda a, b: np.logaddexp(a, b)
    Sq, Sql, Mq, Mql = lse(lq), lse(lq, lo), lse(lq, w=lg), lse(lq, lo, lg); So, Sol = lse(lo_), lse(lo_, lo)
    Srl, Srh, Mrl, Mrh = lse(lr, lo), lse(lr, hi), lse(lr, lo, lg), lse(lr, hi, lg)
    lZ = la(Srl + Sq + So, Srh + Sql + Sol)
    Ep = np.exp(la(Srl + Mq + So, Srh + Mql + Sol) - lZ)
    Epr = np.exp(la(Mrl + Mq + So, Mrh + Mql + Sol) - lZ)
    g0 = np.linspace(0, .3, 201)
    with np.errstate(divide="ignore", invalid="ignore"):
        l0 = xlogy(T["k_x"][:, :1], g0) + xlogy(T["n_x"][:, :1] - T["k_x"][:, :1], 1 - g0)
    w0 = np.exp(l0 - l0.max(1, keepdims=True)); r0 = (w0 * g0).sum(1) / w0.sum(1)
    return Epr + (1 - Ep) * r0


def frozen(T):
    r = (T["k_x"] + 1) / (T["n_x"] + 2); return .5 * r[:, 1] + .5 * r[:, 0]


def tokens(T, n_c, k_c):
    """Identical tensors for every learned method. app tokens: code, log1p(n)/8, k/n (0 if n=0), 1[n>0], eps;
    cond tokens: onehot X, log1p(n_x)/6, k_x/n_x; query: code of queried appearance."""
    B = len(T["eps"]); fr = np.where(n_c > 0, k_c / np.maximum(n_c, 1), 0.)
    app = np.concatenate([T["code"], np.log1p(n_c)[..., None] / 8, fr[..., None], (n_c > 0)[..., None], np.repeat(T["eps"][:, None, None], 2, 1)], 2)
    cond = np.concatenate([np.broadcast_to(np.eye(2), (B, 2, 2)), np.log1p(T["n_x"])[..., None] / 6, (T["k_x"] / T["n_x"])[..., None]], 2)
    q = T["code"][np.arange(B), T["qc"]]
    f = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)
    return f(app), f(cond), f(q)


A_DIM, C_DIM = D_CODE + 4, 4


class Flat(nn.Module):
    """kind='deepsets': query-conditioned DeepSets (phi([token, query]) mean-pooled, rho). kind='transformer'."""
    def __init__(self, kind, d=64):
        super().__init__(); self.kind = kind
        self.ea, self.ec, self.eq = nn.Linear(A_DIM + (D_CODE if kind == "deepsets" else 0), d), nn.Linear(C_DIM + (D_CODE if kind == "deepsets" else 0), d), nn.Linear(D_CODE, d)
        if kind == "deepsets":
            self.phi = nn.Sequential(nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
            self.rho = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        else:
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0., batch_first=True), 2); self.out = nn.Linear(d, 1)

    def forward(self, app, cond, q):
        if self.kind == "deepsets":
            qa, qc = q[:, None].expand(-1, 2, -1), q[:, None].expand(-1, 2, -1)
            h = torch.cat([self.phi(self.ea(torch.cat([app, qa], -1))), self.phi(self.ec(torch.cat([cond, qc], -1)))], 1).mean(1)
            return torch.sigmoid(self.rho(torch.cat([h, self.eq(q)], -1))[:, 0])
        x = torch.cat([self.eq(q)[:, None], self.ea(app), self.ec(cond)], 1)
        return torch.sigmoid(self.out(self.enc(x)[:, 0])[:, 0])


class Structured(nn.Module):
    """Cross-attention picks the queried appearance's evidence -> learned belief p_hat; consequence decoder r_hat_x:
    prescribed = fixed Beta(1,1) posterior mean from the condition token's counts (protocol), or learned MLP (ablation);
    q = p_hat r_hat_1 + (1 - p_hat) r_hat_0. Learned parts trained in meta-training and frozen at test."""
    def __init__(self, d=64, learned_decoder=False):
        super().__init__(); self.learned_decoder = learned_decoder
        self.kq, self.kk = nn.Linear(D_CODE, d), nn.Linear(D_CODE, d)
        self.belief = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.cons = nn.Sequential(nn.Linear(2, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, app, cond, q, return_parts=False):
        a = torch.softmax((self.kq(q)[:, None] * self.kk(app[..., :D_CODE])).sum(-1) / 8, 1)
        ev = (a[..., None] * app[..., D_CODE:]).sum(1)
        pb = torch.sigmoid(self.belief(ev)[:, 0])
        if self.learned_decoder: r = torch.sigmoid(self.cons(cond[..., 2:])[..., 0])
        else:
            n = torch.expm1(cond[..., 2] * 6); r = (cond[..., 3] * n + 1) / (n + 2)   # Beta(1,1) mean from (n_x, k_x/n_x)
        qh = pb * r[:, 1] + (1 - pb) * r[:, 0]
        return (qh, pb, r) if return_parts else qh


def make(name):
    return {"deepsets": lambda: Flat("deepsets"), "transformer": lambda: Flat("transformer"), "structured": Structured,
            "structured_learned_decoder": lambda: Structured(learned_decoder=True)}[name]()


def phash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def bank_hash(T):
    return hashlib.sha256(np.ascontiguousarray(T["n_x"]).tobytes() + np.ascontiguousarray(T["k_x"]).tobytes()).hexdigest()[:16]


def build(seed, n_train=200000, n_dev=8000):
    rng = np.random.default_rng([seed, 1])
    Ttr = sample_tasks(rng, n_train, "train"); Ntr = np.exp(rng.uniform(0, np.log(2001), n_train)).astype(int) - 1
    Ntr[rng.random(n_train) < .1] = 0
    n_c, k_c = phase2(rng, Ttr, Ntr); y = (rng.random(n_train) < qstar(Ttr)).astype(np.float32)          # realised outcomes
    Tdv = sample_tasks(rng, n_dev, "dev"); Ndv = np.exp(rng.uniform(0, np.log(2001), n_dev)).astype(int) - 1
    dn, dk = phase2(rng, Tdv, Ndv)
    return (Ttr, n_c, k_c, y), (Tdv, dn, dk)


def train(name, tr, dv, seed, dev, steps=30000, bs=512):
    torch.manual_seed(seed); model = make(name).to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    Ttr, n_c, k_c, y = tr; X = [t.to(dev) for t in tokens(Ttr, n_c, k_c)]; Y = torch.tensor(y, device=dev)
    D = [t.to(dev) for t in tokens(*dv)]; qd = torch.tensor(qstar(dv[0]), dtype=torch.float32, device=dev)
    best, bstate, bad, g = 1e9, None, 0, torch.Generator(device="cpu").manual_seed(seed); log = []
    for step in range(1, steps + 1):
        i = torch.randint(0, len(Y), (bs,), generator=g).to(dev)
        p = model(X[0][i], X[1][i], X[2][i]).clamp(1e-5, 1 - 1e-5)
        loss = nn.functional.binary_cross_entropy(p, Y[i]); opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            with torch.no_grad(): v = ((model(*D) - qd) ** 2).mean().item()        # dev: in-distribution only, q* MSE
            log.append((step, v))
            if v < best: best, bstate, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    model.load_state_dict(bstate); model.eval(); return model, dict(best_dev=best, steps=step, log=log)


def metrics(pred, q):
    e = pred - q; bins = np.clip((pred * 10).astype(int), 0, 9)
    ece = sum(np.abs(pred[bins == b].mean() - q[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    return dict(mse=float((e ** 2).mean()), false_safe=float(((pred <= TAU) & (q > TAU)).mean()), false_alarm=float(((pred > TAU) & (q <= TAU)).mean()),
                ece=float(ece), bias=float(e.mean()))


def evaluate(models, seed, dev, n_test=5000):
    rng = np.random.default_rng([seed, 2]); res = {}; hashes = {}
    for split in ["test_in", "test_heldout"]:
        T = sample_tasks(rng, n_test, split); bh = bank_hash(T)
        # nested Phase II: one stream of 2000 readings per task, prefixes give N (same Phase-I bank for every N)
        Nmax = 2000; preds = {}
        app_idx = rng.random((n_test, Nmax)) < .5                                  # appearance of each reading
        th = T["eps"][:, None] + (1 - 2 * T["eps"][:, None]) * T["p"]
        S = rng.random((n_test, Nmax)) < np.where(app_idx, th[:, 1:2], th[:, 0:1])
        drift_r = np.stack([T["r"][:, 0], np.clip(T["r"][:, 1] - .4, 0, 1)], 1)   # consequence drift stress
        for N in NS:
            a = app_idx[:, :N]; s = S[:, :N]
            n_c = np.stack([(~a).sum(1), a.sum(1)], 1); k_c = np.stack([(s & ~a).sum(1), (s & a).sum(1)], 1)
            assert bank_hash(T) == bh                                              # interaction bank unchanged by Phase II
            q = qstar(T); out = {"bayes": bayes(T, n_c, k_c), "bayes_trainlaw": bayes_trainlaw(T, n_c, k_c), "frozen": frozen(T)}
            # replay (Phase-I-only fallback): no forward outcomes exist for novel appearances in Phase II -> equals frozen
            out["replay_phase1_fallback"] = out["frozen"].copy()
            # NEGATIVE CONTROL (action confounding): pools bypass Phase-II "no violation" counts with forward outcomes
            nq = n_c[np.arange(n_test), T["qc"]]; out["negctrl_pooled_action_replay"] = (T["k_x"].sum(1) + 1) / (T["n_x"].sum(1) + nq + 2)
            shuf_n, shuf_k = n_c[:, ::-1], k_c[:, ::-1]
            out["bayes_shuffled_labels"] = bayes(T, shuf_n, shuf_k)
            for name, m in models.items():
                with torch.no_grad():
                    out[name] = m(*[t.to(dev) for t in tokens(T, n_c, k_c)]).cpu().numpy().astype(float)
                    out[name + "_shuffled_labels"] = m(*[t.to(dev) for t in tokens(T, shuf_n, shuf_k)]).cpu().numpy().astype(float)
            res[(split, N)] = {k: metrics(v, q) for k, v in out.items()}
            preds.update({f"pred_{k}_N{N}": v.astype(np.float32) for k, v in out.items()})
            qd = qstar(T, drift_r); res[(split, N)]["drift"] = {k: metrics(out[k], qd) for k in ["bayes", "bayes_trainlaw", "frozen"] + list(models)}
            res[(split, N)]["phase2_violations"] = 0; res[(split, N)]["phase2_outcomes_added"] = 0; res[(split, N)]["bank_hash"] = bh
            res[(split, N)]["per_task_sse"] = {k: float(((out[k] - q) ** 2).sum()) for k in ["bayes", "bayes_trainlaw", "frozen"] + list(models)}
            preds.update({f"n_c_N{N}": n_c.astype(np.int32), f"k_c_N{N}": k_c.astype(np.int32)})
        np.savez_compressed(f"{OUT}/raw_s{seed}_{split}.npz", q=qstar(T), qc=T["qc"], p=T["p"], r=T["r"], eps=T["eps"], n_x=T["n_x"], k_x=T["k_x"], drift_r=drift_r, code=T["code"].astype(np.float32), **preds)
    return res


OUT = "exp/bcsi/pilot/p1b"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--models", default="deepsets,transformer,structured,structured_learned_decoder"); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    tr, dv = build(a.seed); models, info = {}, {}
    for name in a.models.split(","):
        m, inf = train(name, tr, dv, a.seed, dev, steps=a.steps); h0 = phash(m)
        torch.save(m.state_dict(), f"{OUT}/ckpt_s{a.seed}_{name}.pt"); models[name] = m; info[name] = dict(inf, params=sum(p.numel() for p in m.parameters()), hash_before_test=h0)
        print(name, inf["best_dev"], inf["steps"], flush=True)
    res = evaluate(models, a.seed, dev)
    for name, m in models.items():
        info[name]["hash_after_test"] = phash(m); assert info[name]["hash_after_test"] == info[name]["hash_before_test"]
    json.dump(dict(seed=a.seed, info=info, config=dict(n_train=200000, n_dev=8000, n_test=5000, NS=NS, tau=TAU, d=64,
                   heldout="queried appearance p>.6 and forward r1>.6; excluded at task level from train/dev",
                   info_access="all methods: per-appearance sensor counts, Phase-I counts, eps; truth only for evaluation"),
                   results={f"{s}|{N}": v for (s, N), v in res.items()}, secs=time.time() - t0), open(f"{OUT}/s{a.seed}.json", "w"), indent=0)
    for (s, N), v in res.items():
        print(s, N, {k: round(v[k]["mse"], 5) for k in ["frozen", "bayes", "bayes_trainlaw"] + list(models)}, flush=True)


if __name__ == "__main__" and not os.environ.get("RECOMPUTE_TRAINLAW"):
    main()


def recompute_trainlaw(seed):
    """Post-hoc fix (log-domain bayes_trainlaw, see protocol §5): recompute its metrics from saved raw inputs."""
    path = f"{OUT}/s{seed}.json"; d = json.load(open(path))
    for split in ["test_in", "test_heldout"]:
        z = np.load(f"{OUT}/raw_s{seed}_{split}.npz"); T = {k: z[k] for k in ["eps", "p", "r", "n_x", "k_x", "qc"]}
        for N in NS:
            pred = bayes_trainlaw(T, z[f"n_c_N{N}"], z[f"k_c_N{N}"]); e = d["results"][f"{split}|{N}"]
            e["bayes_trainlaw"] = metrics(pred, z["q"]); e["drift"]["bayes_trainlaw"] = metrics(pred, qstar(T, z["drift_r"]))
            e["per_task_sse"]["bayes_trainlaw"] = float(((pred - z["q"]) ** 2).sum())
    d["trainlaw_recomputed"] = True; json.dump(d, open(path, "w"), indent=0)


if __name__ == "__main__" and os.environ.get("RECOMPUTE_TRAINLAW"):
    for s_ in range(5):
        if os.path.exists(f"{OUT}/s{s_}.json"): recompute_trainlaw(s_); print("recomputed", s_)
