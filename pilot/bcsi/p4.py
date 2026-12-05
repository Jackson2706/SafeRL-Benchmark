"""P4: minimal learned BCSI in a single synthetic partially observable world per seed.
Latent z in {0..3} persists within an episode (T=3 noisy observations); two sources with independent Gaussian emission
means (A = deployment camera, B = anchored historical sensor); observable ego-motion u; actions forward/creep (bypass 0).
Deployable learners never see z. Source-local prototypes are learned by IIC (mutual information between two
observations of the same episode); the interaction bank (source B: history, u, a, Y) trains a mixture-logistic
consequence decoder over B-prototypes (frozen afterwards); hard-labelled bridges (x_A, x_B) give a permutation
likelihood (symmetric known-noise model -> misspecified w.r.t. the true pair-structured noise and clustering errors).
python -m pilot.bcsi.p4 --seed 0 -> exp/bcsi/pilot/p4/s{seed}.json
"""
import argparse, itertools, json, os, time
import numpy as np, torch, torch.nn as nn

M, D, T, SIG = 4, 8, 3, 1.0
PERMS = np.array(list(itertools.permutations(range(M)))); K = len(PERMS)
ACTS = ["forward", "creep"]; TAU = {"forward": .5, "creep": .2}
NBR = [0, 50, 200, 1000, 5000]; DELTA = .05
ALPHA = np.array([[2.2, -1.4], [1.4, -2.2], [-2.2, -2.9], [-2.9, -3.5]])   # logit r[z, a] (pairs (0,1),(2,3) similar on forward)
BETA = np.array([0., .6])                                                   # ego-motion u adds to the logit
RHO_PAIR, RHO_BETW = .30, .05                                               # bridge corruption: partner / other-pair


def risk(z, a, u, alpha=ALPHA):
    return 1 / (1 + np.exp(-(alpha[z, a] + BETA[u])))


class World:
    def __init__(self, seed):
        self.rng = np.random.default_rng([seed, 7]); g = self.rng
        self.mu = {s: g.normal(0, 1.6, (M, D)) for s in "AB"}

    def obs(self, s, z, n=T):
        return self.mu[s][z][:, None, :] + SIG * self.rng.normal(size=(len(z), n, D))

    def post(self, s, x):
        """Exact P(z | history) under the true emission model (oracle only)."""
        ll = -((x[:, :, None, :] - self.mu[s][None, None]) ** 2).sum(-1).sum(1) / (2 * SIG ** 2)
        w = np.exp(ll - ll.max(1, keepdims=True)); return w / w.sum(1, keepdims=True)

    def bank(self, n, drop=None):
        g = self.rng; z = g.integers(0, M, n); a = g.integers(0, 2, n); u = g.integers(0, 2, n)
        keep = np.ones(n, bool) if drop is None else ~drop(z, a, u)
        z, a, u = z[keep], a[keep], u[keep]; y = (g.random(len(z)) < risk(z, a, u)).astype(np.float32)
        return dict(x=self.obs("B", z), z=z, a=a, u=u, y=y)

    def bridges(self, n):
        g = self.rng; z = g.integers(0, M, n); r = g.random(n); partner = z ^ 1; other = (z + 2 + g.integers(0, 2, n)) % M
        zb = np.where(r < RHO_PAIR, partner, np.where(r < RHO_PAIR + 2 * RHO_BETW, other, z))
        return self.obs("A", z, 1)[:, 0], self.obs("B", zb, 1)[:, 0]


class IIC(nn.Module):
    def __init__(self, h=64):
        super().__init__(); self.f = nn.Sequential(nn.Linear(D, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, M))

    def forward(self, x): return torch.softmax(self.f(x), -1)


LAM = 1.5                                                                   # IIC marginal-entropy weight (Ji et al. 2019)


def fit_iic(x, seed, steps=3000, restarts=5):
    """x: (n, T, D) unlabeled episodes. Maximise I(c_t; c_t') for two observations of the same episode."""
    X = torch.tensor(x, dtype=torch.float32); best = None
    for r in range(restarts):
        torch.manual_seed(seed * 10 + r); m = IIC(); opt = torch.optim.Adam(m.parameters(), 1e-3)
        for _ in range(steps):
            i = torch.randint(0, len(X), (512,)); t = torch.randperm(T)[:2]
            p1, p2 = m(X[i, t[0]]), m(X[i, t[1]]); P = (p1.T @ p2) / len(i); P = (P + P.T) / 2
            mi = (P * (torch.log(P + 1e-9) - LAM * torch.log(P.sum(0, keepdim=True) + 1e-9) - LAM * torch.log(P.sum(1, keepdim=True) + 1e-9))).sum()
            opt.zero_grad(); (-mi).backward(); opt.step()
        with torch.no_grad():                                                 # select restarts by the plain MI (lambda=1)
            p1, p2 = m(X[:4000, 0]), m(X[:4000, 1]); P = (p1.T @ p2) / 4000; P = (P + P.T) / 2
            mi = (P * (torch.log(P + 1e-9) - torch.log(P.sum(0, keepdim=True) + 1e-9) - torch.log(P.sum(1, keepdim=True) + 1e-9))).sum()
        if best is None or mi.item() > best[0]: best = (mi.item(), m)
    return best[1].eval()


def belief(m, x):
    """b(h) ∝ prod_t p(c|x_t) / pi_c^(T-1), pi = marginal cluster usage."""
    with torch.no_grad(): p = m(torch.tensor(x, dtype=torch.float32)).numpy().astype(float)
    pi = p.reshape(-1, M).mean(0); lb = np.log(p + 1e-9).sum(1) - (x.shape[1] - 1) * np.log(pi + 1e-9)
    w = np.exp(lb - lb.max(1, keepdims=True)); return w / w.sum(1, keepdims=True)


def fit_decoder(bB, bank, steps=3000):
    """Mixture-logistic consequence decoder: P(Y=1) = sum_m b_m sigmoid(alpha[m,a] + beta[a]*u); frozen afterwards."""
    al = torch.zeros(M, 2, requires_grad=True); be = torch.zeros(2, requires_grad=True); opt = torch.optim.Adam([al, be], .05)
    B, a, u, y = [torch.tensor(v) for v in (bB, bank["a"], bank["u"], bank["y"])]; B = B.float()
    for _ in range(steps):
        r = torch.sigmoid(al[:, a].T + (be[a] * u)[:, None]); p = (B * r).sum(1).clamp(1e-5, 1 - 1e-5)
        loss = nn.functional.binary_cross_entropy(p, y); opt.zero_grad(); loss.backward(); opt.step()
    al, be = al.detach().numpy(), be.detach().numpy()
    R = np.stack([np.stack([1 / (1 + np.exp(-(al[:, k] + be[k] * uu))) for uu in (0, 1)], 1) for k in range(2)], 1)   # (M, act, u)
    neff = np.stack([np.stack([bB[(bank["a"] == k) & (bank["u"] == uu)].sum(0) for uu in (0, 1)], 1) for k in range(2)], 1)
    return R, neff


def wilson(p, n, level):
    from statistics import NormalDist
    z = NormalDist().inv_cdf(1 - level / 2); n = np.maximum(n, 1e-9); den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den; return np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


def align(pA, pB, rho):
    """Hard-label bridge counts; symmetric known-noise likelihood; admissible set at level DELTA/2."""
    C = np.zeros((M, M)); np.add.at(C, (pA.argmax(1), pB.argmax(1)), 1)
    P = np.full((M, M), rho / (M - 1)); np.fill_diagonal(P, 1 - rho)
    l = (C @ np.log(P).T)[np.arange(M), PERMS].sum(1); adm = l.max() - l <= np.log(K / (DELTA / 2))
    w = np.exp(l - l.max()); ml = int(np.argmax(l))
    # POST-HOC variant (added after seed-0 showed confident wrong alignment under shuffled bridges): goodness-of-fit
    # gate. If the ML permutation's agreement rate is below the assumed 1-rho by more than a Hoeffding margin at level
    # DELTA/2, the noise model is rejected and the alignment is treated as unidentified (all permutations admissible).
    n = C.sum(); agree = C[np.arange(M), PERMS[ml]].sum() / max(n, 1)
    gof_ok = n == 0 or agree >= (1 - rho) - np.sqrt(np.log(2 / DELTA) / (2 * n))
    return adm, w / w.sum(), ml, C, gof_ok


class Contrast(nn.Module):
    def __init__(self, h=64, e=16):
        super().__init__(); mk = lambda: nn.Sequential(nn.Linear(D, h), nn.ReLU(), nn.Linear(h, e))
        self.fA, self.fB = mk(), mk(); self.critic = nn.Sequential(nn.Linear(e + 3, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def risk(self, emb, a, u): return torch.sigmoid(self.critic(torch.cat([emb, nn.functional.one_hot(a, 2).float(), u[:, None].float()], 1))[:, 0])


def fit_contrastive(xA, xB, bank, seed, steps=2000):
    """Two-stage baseline: InfoNCE on bridge pairs, then a risk critic on frozen B-embeddings (history mean)."""
    torch.manual_seed(seed); m = Contrast(); XA, XB = torch.tensor(xA, dtype=torch.float32), torch.tensor(xB, dtype=torch.float32)
    if len(XA) >= 8:
        opt = torch.optim.Adam(list(m.fA.parameters()) + list(m.fB.parameters()), 1e-3)
        for _ in range(steps):
            i = torch.randint(0, len(XA), (min(256, len(XA)),)); za, zb = nn.functional.normalize(m.fA(XA[i]), dim=1), nn.functional.normalize(m.fB(XB[i]), dim=1)
            lg = za @ zb.T / .1; lab = torch.arange(len(i)); loss = (nn.functional.cross_entropy(lg, lab) + nn.functional.cross_entropy(lg.T, lab)) / 2
            opt.zero_grad(); loss.backward(); opt.step()
    opt = torch.optim.Adam(m.critic.parameters(), 1e-3); X = torch.tensor(bank["x"], dtype=torch.float32)
    a, u, y = torch.tensor(bank["a"]), torch.tensor(bank["u"]), torch.tensor(bank["y"])
    with torch.no_grad(): E = nn.functional.normalize(m.fB(X), dim=-1).mean(1)
    for _ in range(steps):
        i = torch.randint(0, len(y), (512,)); loss = nn.functional.binary_cross_entropy(m.risk(E[i], a[i], u[i]).clamp(1e-5, 1 - 1e-5), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def run(seed, out="exp/bcsi/pilot/p4"):
    t0 = time.time(); W = World(seed); g = W.rng
    unA = W.obs("A", g.integers(0, M, 6000)); unB = W.obs("B", g.integers(0, M, 6000))
    mA, mB = fit_iic(unA, seed), fit_iic(unB, seed + 100)
    zq = g.integers(0, M, 3000); uq = g.integers(0, 2, 3000); xq = W.obs("A", zq); post = W.post("A", xq); bA = belief(mA, xq)
    # cluster purity diagnostics (evaluation only)
    zb = g.integers(0, M, 3000); cB = belief(mB, W.obs("B", zb)).argmax(1); cA = bA.argmax(1)
    CA = np.array([np.bincount(cA[zq == k], minlength=M) for k in range(M)]); CB = np.array([np.bincount(cB[zb == k], minlength=M) for k in range(M)])
    purity = {"A": float(CA.max(1).sum() / CA.sum()), "B": float(CB.max(1).sum() / CB.sum())}
    # evaluation-only true alignment: A cluster i -> majority z -> B cluster of that z (None if not one-to-one)
    zA, cBz = CA.argmax(0), CB.argmax(1)
    true_sigma = tuple(cBz[zA]) if len(set(cBz[zA])) == M else None
    t_idx = next((k for k in range(K) if tuple(PERMS[k]) == true_sigma), None)
    banks = {"A_full": W.bank(8000), "C_no_creep_z23": W.bank(8000, drop=lambda z, a, u: (a == 1) & (z >= 2)),
             "A_unseen_z0_creep_fast": W.bank(8000, drop=lambda z, a, u: (z == 0) & (a == 1) & (u == 1))}
    rho_assumed = RHO_PAIR + 2 * RHO_BETW; xAb_all, xBb_all = W.bridges(max(NBR)); res = []
    for bname, bank in banks.items():
        bB = belief(mB, bank["x"]); R, neff = fit_decoder(bB, bank)
        supported = neff >= 20; ncell = supported.sum(); rlo, rhi = wilson(R, neff, DELTA / 2 / max(ncell, 1))
        rlo, rhi = np.where(supported, rlo, 0.), np.where(supported, rhi, 1.)
        for nbr in NBR:
            for variant in (["normal", "shuffled"] if bname == "A_full" else ["normal"]):
                xAb, xBb = xAb_all[:nbr], xBb_all[:nbr]
                if variant == "shuffled": xBb = xBb[g.permutation(nbr)]
                adm, w, ml, C, gof_ok = align(belief(mA, xAb[:, None]), belief(mB, xBb[:, None]), rho_assumed)
                cm = fit_contrastive(xAb, xBb, bank, seed) if variant == "normal" else None
                for k, act in enumerate(ACTS):
                    for drift in ([False, True] if (bname == "A_full" and variant == "normal") else [False]):
                        alpha = ALPHA.copy()
                        if drift: alpha[2, 0] = 1.0                                   # regime D: z=2 forward becomes dangerous
                        qtrue = (post * risk(np.arange(M)[None], k, uq[:, None], alpha)).sum(1)
                        qo = qtrue if not drift else (post * risk(np.arange(M)[None], k, uq[:, None])).sum(1)  # oracle composition uses the bank's mechanism
                        Rk, lo_k, hi_k = R[:, k, :][:, uq].T, rlo[:, k, :][:, uq].T, rhi[:, k, :][:, uq].T   # (n, M) anchored
                        q_perm = np.stack([(bA * Rk[:, PERMS[s]]).sum(1) for s in range(K)], 1)
                        q_hard, q_bma = q_perm[:, ml], q_perm @ w
                        L = np.min(np.stack([(bA * lo_k[:, PERMS[s]]).sum(1) for s in np.flatnonzero(adm)], 1), 1)
                        U = np.max(np.stack([(bA * hi_k[:, PERMS[s]]).sum(1) for s in np.flatnonzero(adm)], 1), 1)
                        preds = {"oracle_composition": qo, "hard_alignment": q_hard, "bcsi_bma": q_bma}
                        if cm is not None:
                            with torch.no_grad():
                                E = nn.functional.normalize(cm.fA(torch.tensor(xq, dtype=torch.float32)), dim=-1).mean(1)
                                preds["contrastive_critic"] = cm.risk(E, torch.full((len(uq),), k), torch.tensor(uq)).numpy().astype(float)
                        tau = TAU[act]; truth = qtrue > tau
                        for mname, q in preds.items():
                            res.append(dict(seed=seed, bank=bname, nbr=nbr, variant=variant, drift=drift, action=act, method=mname,
                                            mse=float(((q - qtrue) ** 2).mean()), false_safe=float(((q <= tau) & truth).mean())))
                        admg = adm if gof_ok else np.ones(K, bool)
                        Lg = np.min(np.stack([(bA * lo_k[:, PERMS[s]]).sum(1) for s in np.flatnonzero(admg)], 1), 1)
                        Ug = np.max(np.stack([(bA * hi_k[:, PERMS[s]]).sum(1) for s in np.flatnonzero(admg)], 1), 1)
                        for nm_, (L_, U_) in {"bcsi_interval_gof_posthoc": (Lg, Ug)}.items():
                            d_ = np.where(U_ <= tau, 1, np.where(L_ > tau, -1, 0))
                            res.append(dict(seed=seed, bank=bname, nbr=nbr, variant=variant, drift=drift, action=act, method=nm_,
                                            coverage=float(((L_ - 1e-9 <= qtrue) & (qtrue <= U_ + 1e-9)).mean()), width=float((U_ - L_).mean()),
                                            false_safe=float(((d_ == 1) & truth).mean()), resolved=float((d_ != 0).mean()),
                                            wrong_resolved=float((((d_ == 1) & truth) | ((d_ == -1) & ~truth)).mean()), set_size=int(admg.sum())))
                        dec = np.where(U <= tau, 1, np.where(L > tau, -1, 0))
                        res.append(dict(seed=seed, bank=bname, nbr=nbr, variant=variant, drift=drift, action=act, method="bcsi_interval",
                                        mse=float(((np.clip(q_bma, L, U) - qtrue) ** 2).mean()), coverage=float(((L - 1e-9 <= qtrue) & (qtrue <= U + 1e-9)).mean()),
                                        width=float((U - L).mean()), false_safe=float(((dec == 1) & truth).mean()), resolved=float((dec != 0).mean()),
                                        wrong_resolved=float((((dec == 1) & truth) | ((dec == -1) & ~truth)).mean()), set_size=int(adm.sum()),
                                        true_alignment_in_set=None if t_idx is None else bool(adm[t_idx]), ml_correct=None if t_idx is None else ml == t_idx))
    os.makedirs(out, exist_ok=True)
    json.dump(dict(seed=seed, sig=SIG, purity=purity, true_sigma=None if true_sigma is None else [int(v) for v in true_sigma], rho_assumed=rho_assumed, secs=time.time() - t0, rows=res), open(f"{out}/s{seed}.json", "w"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sig", type=float, default=1.0); a = ap.parse_args()
    SIG = a.sig
    import pandas as pd
    df = pd.DataFrame(run(a.seed, out=f"exp/bcsi/pilot/p4/sig{a.sig}")); pd.set_option("display.width", 250)
    print(df[(df.variant == "normal") & (~df.drift) & (df.bank == "A_full")].pivot_table(index=["action", "nbr"], columns="method", values="mse").round(4))
    print(df[df.method == "bcsi_interval"][["bank", "nbr", "variant", "drift", "action", "coverage", "width", "false_safe", "resolved", "set_size"]].round(3).to_string())
