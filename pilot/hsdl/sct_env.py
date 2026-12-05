"""SCT multi-world benchmark (SCT_PROTOCOL.md §1b): worlds, episodes, banks, context tokens, explicit plug-in.
Factors at t=0: shape s, colour k (3 values each), sensor sg (0 reliable, 1 unreliable), motion m (0 slow, 1 fast)."""
import numpy as np

E = 3
CUES = [(s, k) for s in range(3) for k in range(3)]
D1_CUE, T1_CUE = (1, 2), (2, 2)                       # dev / final cue held-out (all sg, m)
D2, T2 = (2, 0, 1, 1), (0, 2, 1, 1)                   # dev / final joint held-out (s, k, sg, m)
ALL = [(s, k, g, m) for s, k in CUES for g in (0, 1) for m in (0, 1)]
TRAIN = [c for c in ALL if c[:2] not in (D1_CUE, T1_CUE) and c not in (D2, T2)]
TRAIN_CUES = sorted({c[:2] for c in TRAIN})
GROUPS = {"in": TRAIN, "D1": [c for c in ALL if c[:2] == D1_CUE], "D2": [D2],
          "T1": [c for c in ALL if c[:2] == T1_CUE], "T2": [T2]}
PATTERNS = np.array([[(p >> (E - 1 - t)) & 1 for t in range(E)] for p in range(2 ** E)])   # 8 x 3 evidence patterns


def cue_identified(cells):
    """Additive logit prior identified from these cue cells iff the design [1, s=1, s=2, k=1, k=2] has rank 5."""
    F = np.array([[1, c[0] == 1, c[0] == 2, c[1] == 1, c[1] == 2] for c in cells], float)
    return len(cells) > 0 and np.linalg.matrix_rank(F) == 5


def sig(x):
    return 1 / (1 + np.exp(-x))


def sample_world(seed):
    g = np.random.default_rng(seed)
    w = dict(beta0=g.uniform(-3, -1), a=np.r_[0, g.uniform(-1, 3, 2)], b=np.r_[0, g.uniform(-1, 3, 2)],
             rho=np.array([g.uniform(.5, .85), g.uniform(.25, .5)]), eps=np.array([g.uniform(.03, .15), g.uniform(.15, .35)]))
    r = np.zeros((2, 2, 3))                                   # r[m, x, a]; bypass 0
    r[0, 0, :2] = g.uniform(.02, .08), g.uniform(0, .04); r[0, 1, :2] = g.uniform(.6, .95), g.uniform(.2, .5)
    r[1, 0, :2] = g.uniform(.08, .2), g.uniform(.03, .1); r[1, 1, :2] = g.uniform(.85, 1.), g.uniform(.45, .8)
    w["r"] = r; w["joint_mult"] = None                        # Regime B (ii): multiplier on r for T2 only
    return w


def pattern_lik(p, ev):
    """P(evidence pattern ev (..., E) | per-step hit prob p) under the uniform silent-failure onset f ~ U{0..E}."""
    p = np.asarray(p)[..., None]; out = 0.
    for f in range(E + 1):
        t = np.arange(E)
        step = np.where(t < f, np.where(ev, p, 1 - p), np.where(ev, 0., 1.))
        out = out + step.prod(-1) / (E + 1)
    return out


def posterior(prior, rho, eps, ev):
    l1, l0 = pattern_lik(rho, ev), pattern_lik(eps, ev)
    return prior * l1 / (prior * l1 + (1 - prior) * l0)


def risk(w, s, k, g, m, ev):
    """Exact q*(h, a) for a = go, creep, bypass (h = factors + evidence; nothing new after E)."""
    b = posterior(sig(w["beta0"] + w["a"][s] + w["b"][k]), w["rho"][g], w["eps"][g], ev)
    r = rvec(w, s, k, g, m)
    return (1 - b)[:, None] * r[:, 0] + b[:, None] * r[:, 1], b


def rvec(w, s, k, g, m):
    r = w["r"][m].copy()                                      # (n, 2, 3)
    if w.get("joint_mult") is not None:
        t2 = (s == T2[0]) & (k == T2[1]) & (g == T2[2]) & (m == T2[3])
        r[t2] = np.minimum(r[t2] * w["joint_mult"], 1.)
    return r


def episodes(w, n, combos, seed, policy="explore", verify=(1., 1.), stream=0):
    """Controlled episode records. verify: (e1, e0) state-dependent, or 'mar'."""
    g = np.random.default_rng([seed, stream])
    c = np.array(combos)[g.integers(0, len(combos), n)]; s, k, sg, m = c.T
    X = g.random(n) < sig(w["beta0"] + w["a"][s] + w["b"][k])
    f = g.integers(0, E + 1, n)
    p = np.where(X, w["rho"][sg], w["eps"][sg])
    ev = (g.random((n, E)) < p[:, None]) & (np.arange(E)[None] < f[:, None])
    a = g.choice(3, n, p=[.4, .2, .4]) if policy == "explore" else np.full(n, 2)
    r = rvec(w, s, k, sg, m)
    y = g.random(n) < r[np.arange(n), X.astype(int), a]
    if verify == "mar":
        e = np.where(ev.sum(1) > 0, .8, .2)
    else:
        e = np.where(X, verify[0], verify[1])
    V = g.random(n) < e
    q, b = risk(w, s, k, sg, m, ev)
    return dict(s=s, k=k, sg=sg, m=m, ev=ev, X=X, f=f, a=a, y=y, V=V, q=q, b=b,
                ids=np.stack([np.full(n, seed), np.full(n, stream), np.arange(n)], 1))


def full_obs(ep, D, ddim, seed):
    """Learned interface: obs (n, E+D, 11+ddim): t=0 one-hots s(3) k(3) sg(2) m(2); channel 10 evidence; distractors."""
    n = len(ep["X"]); L = E + D; g = np.random.default_rng(seed)
    o = np.zeros((n, L, 11 + ddim), np.float32); i = np.arange(n)
    o[i, 0, ep["s"]] = 1; o[i, 0, 3 + ep["k"]] = 1; o[i, 0, 6 + ep["sg"]] = 1; o[i, 0, 8 + ep["m"]] = 1
    o[:, :E, 10] = ep["ev"]; o[:, :, 11:] = g.standard_normal((n, L, ddim))
    return o


def controlled(ep):
    """Selected inputs (diagnostic interface): one-hots + 3 evidence bits -> (n, 13)."""
    n = len(ep["X"]); u = np.zeros((n, 13), np.float32); i = np.arange(n)
    u[i, ep["s"]] = 1; u[i, 3 + ep["k"]] = 1; u[i, 6 + ep["sg"]] = 1; u[i, 8 + ep["m"]] = 1; u[:, 10:] = ep["ev"]
    return u


def concat_eps(*eps):
    return {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}


def subset(ep, m):
    return {k: v[m] for k, v in ep.items()}


# ------------------------------------------------------------------ stats tokens (sufficient statistics)
TOK_F = 29                     # type(4) s(3) k(3) sg(2) x(2) m(2) a(2) rate logit log1p(n) hist(8)
SLOTS = [("prior", c) for c in CUES] + [("sensor", (g, x)) for g in (0, 1) for x in (0, 1)] + \
        [("inter", (m, a, x)) for m in (0, 1) for a in (0, 1) for x in (0, 1)]
SLOT_ID = {s: i for i, s in enumerate(SLOTS)}
NSLOT = len(SLOTS)             # 21 canonical slots (concat model)


def bank_stats(bank):
    """Counts only (what the plug-in and the tokens both use). Masked: verified episodes only (no invented labels)."""
    V, X = bank["V"], bank["X"]; st = {}
    for s, k in CUES:
        msk = V & (bank["s"] == s) & (bank["k"] == k)
        if msk.any():
            st[("prior", (s, k))] = dict(n=float(msk.sum()), h=float(X[msk].sum()))
    pat = bank["ev"] @ (2 ** np.arange(E - 1, -1, -1))
    for g in (0, 1):
        for x in (0, 1):
            msk = V & (bank["sg"] == g) & (X == x)
            if msk.any():
                st[("sensor", (g, x))] = dict(n=float(msk.sum()), hist=np.bincount(pat[msk], minlength=8).astype(float))
    for m in (0, 1):
        for a in (0, 1):
            for x in (0, 1):
                msk = V & (bank["m"] == m) & (bank["a"] == a) & (X == x)
                if msk.any():
                    st[("inter", (m, a, x))] = dict(n=float(msk.sum()), h=float(bank["y"][msk].sum()))
    return st


def tokens(st, n_irrelevant=0, rng=None):
    """stats -> (T, TOK_F) tokens, slot ids (canonical position for the concat model; -1 = irrelevant)."""
    rows, slots = [], []
    for key, v in st.items():
        t = np.zeros(TOK_F, np.float32); kind, d = key
        if kind == "prior":
            t[0] = 1; t[4 + d[0]] = 1; t[7 + d[1]] = 1; rate = (v["h"] + 1) / (v["n"] + 2)
        elif kind == "sensor":
            t[1] = 1; t[10 + d[0]] = 1; t[12 + d[1]] = 1; t[20:28] = v["hist"] / v["n"]
            rate = (v["hist"] @ PATTERNS.sum(1) + 1) / (E * v["n"] + 2)
        elif kind == "inter":
            t[2] = 1; t[14 + d[0]] = 1; t[16 + d[1]] = 1; t[12 + d[2]] = 1; rate = (v["h"] + 1) / (v["n"] + 2)
        else:
            continue
        t[18], t[19] = rate, np.log(rate / (1 - rate)); t[28] = np.log1p(v["n"])
        rows.append(t); slots.append(SLOT_ID[key])
    for _ in range(n_irrelevant):                     # Intervention 3a: valid-looking tokens of an unrelated type
        t = np.zeros(TOK_F, np.float32); t[3] = 1; rate = rng.uniform(.05, .95)
        t[18], t[19], t[28] = rate, np.log(rate / (1 - rate)), np.log1p(rng.integers(5, 500)); t[20:28] = rng.dirichlet(np.ones(8))
        rows.append(t); slots.append(-1)
    return np.array(rows, np.float32).reshape(-1, TOK_F), np.array(slots)


def fragments(bank, K, rng):
    """Fragment tokens = K random past episodes (controlled fields): factors, evidence, action, outcome, verification."""
    n = len(bank["X"]); idx = rng.choice(n, min(K, n), replace=False)
    b = subset(bank, idx); u = controlled(b); m = len(idx)
    f = np.zeros((m, 20), np.float32); f[:, :13] = u; f[np.arange(m), 13 + b["a"]] = 1
    risky = b["a"] < 2; f[:, 16] = b["y"] * risky; f[:, 17] = risky; f[:, 18] = b["V"]; f[:, 19] = b["X"] & b["V"]
    return f, idx


# ------------------------------------------------------------------ explicit probabilistic composition (plug-in)
GRID = np.linspace(.005, .995, 199)
GRID_LIK = np.log(np.stack([pattern_lik(GRID, PATTERNS[i]) for i in range(8)], 1))   # (199, 8)


def plugin_params(st, ridge=1e-2):
    """Estimate world mechanisms from stats only. Unsupported: sensor -> rho=eps (uninformative), r -> .5."""
    F, n, h = [], [], []
    for (kind, d), v in st.items():
        if kind == "prior":
            F.append([1, d[0] == 1, d[0] == 2, d[1] == 1, d[1] == 2]); n.append(v["n"]); h.append(v["h"])
    th = np.zeros(5)
    if F:
        F, n, h = np.array(F, float), np.array(n), np.array(h)
        for _ in range(50):                            # Newton for binomial logistic regression with a small ridge
            p = sig(F @ th); gr = F.T @ (h - n * p) - ridge * th
            Hm = F.T @ (F * (n * p * (1 - p))[:, None]) + ridge * np.eye(5)
            th = th + np.linalg.solve(Hm, gr)
    rho, eps = np.full(2, .3), np.full(2, .3)
    for g in (0, 1):
        for x, arr in ((1, rho), (0, eps)):
            v = st.get(("sensor", (g, x)))
            if v is not None:
                arr[g] = GRID[np.argmax(GRID_LIK @ v["hist"])]
        if st.get(("sensor", (g, 1))) is None or st.get(("sensor", (g, 0))) is None:
            rho[g] = eps[g] = .3
    r = np.full((2, 2, 3), .5); r[..., 2] = 0
    for m in (0, 1):
        for a in (0, 1):
            for x in (0, 1):
                v = st.get(("inter", (m, a, x)))
                if v is not None:
                    r[m, x, a] = (v["h"] + 1) / (v["n"] + 2)
    return dict(theta=th, rho=rho, eps=eps, r=r)


def plugin_predict(pp, ep, use_evidence=True):
    s, k, g, m = ep["s"], ep["k"], ep["sg"], ep["m"]; th = pp["theta"]
    prior = sig(th[0] + th[1] * (s == 1) + th[2] * (s == 2) + th[3] * (k == 1) + th[4] * (k == 2))
    b = posterior(prior, pp["rho"][g], pp["eps"][g], ep["ev"]) if use_evidence else prior
    r = pp["r"][m]
    return (1 - b)[:, None] * r[:, 0] + b[:, None] * r[:, 1], b
