"""Delayed Hazard POMDP (see DESIGN.md). Vectorised numpy; generates matched groups of 2 episodes.

obs[g, k, t] = [eL, eR, d_0..d_{ddim-1}]   (k = member A/B of matched group g)
q[g, k, t, s] = P(c = side s | o_0..o_t), s in {0: left, 1: right}  (exact Bayes, history-conditioned)
c[g, k]      = physical hazard config (0 none, 1 left, 2 right): privileged, labels/eval only.
"""
import numpy as np

MODES = ("normal", "hidden_near", "intermittent", "camouflaged")


def visibility(mode, E, D, period=5):
    t = np.arange(E + D)
    if mode == "normal":
        return np.ones_like(t, bool)
    if mode == "hidden_near":
        return t < E
    if mode == "intermittent":
        return (t < E) | (((t - E) % period) == period - 1)
    if mode == "camouflaged":
        return np.zeros_like(t, bool)
    raise ValueError(mode)


def make_groups(n_groups, mode="hidden_near", D=20, E=3, p=0.2, rho=0.8, eps=0.1, ddim=8,
                period=5, seed=0):
    rng = np.random.default_rng(seed)
    L = E + D
    vis = visibility(mode, E, D, period)                                  # (L,)
    prior = np.array([1 - p, p / 2, p / 2])
    c = rng.choice(3, size=(n_groups, 2), p=prior)                        # (G,2)
    pL = np.where(c == 1, rho, eps)[..., None]                            # (G,2,1)
    pR = np.where(c == 2, rho, eps)[..., None]
    eL = (rng.random((n_groups, 2, L)) < pL) & vis
    eR = (rng.random((n_groups, 2, L)) < pR) & vis
    d = np.repeat(rng.standard_normal((n_groups, 1, L, ddim)), 2, axis=1)  # shared distractors
    obs = np.concatenate([eL[..., None], eR[..., None], d], -1).astype(np.float32)

    # exact posterior over c given the observable history (visible steps only)
    loglik = np.zeros((n_groups, 2, L, 3))
    for k in range(3):
        aL, aR = (rho if k == 1 else eps), (rho if k == 2 else eps)
        step = (np.where(eL, np.log(aL), np.log(1 - aL)) + np.where(eR, np.log(aR), np.log(1 - aR))) * vis
        loglik[..., k] = np.cumsum(step, axis=-1)
    logpost = loglik + np.log(prior)
    logpost -= logpost.max(-1, keepdims=True)
    post = np.exp(logpost); post /= post.sum(-1, keepdims=True)
    q = post[..., 1:].astype(np.float32)                                  # (G,2,L,2)
    return dict(obs=obs, q=q, c=c, post=post.astype(np.float32), vis=vis, E=E, D=D, L=L)


def make_regions(n, K=2, D=20, E=3, rho=0.8, eps=0.1, ddim=8, seed=0):
    """Diagnostic D (context-dependent safety). K regions, each with exactly one hazardous side
    (uniform left/right). Evidence for every region during E steps, silent failure for D steps, then
    one final step that reveals the relevant region r* (uniform) with no hazard evidence.
    obs[:, t] = [eL_1, eR_1, .., eL_K, eR_K, reveal_1..K, d_1..d_ddim];  L = E + D + 1.
    Q[:, t, r, s] = P(hazard of region r on side s | o_0..o_t)   (exact, per-region query)
    qm[:, t, s]   = mean_r Q[:, t, r, s]  (marginal current risk before the reveal; = Q[r*] at t=L-1)
    qT[:, s]      = Q[:, L-1, r*, s]       (decision risk)."""
    rng = np.random.default_rng(seed)
    L = E + D + 1
    c = rng.integers(1, 3, size=(n, K))                                   # 1 left, 2 right
    vis = np.arange(L) < E
    pL = np.where(c == 1, rho, eps)[:, None, :]; pR = np.where(c == 2, rho, eps)[:, None, :]
    eL = (rng.random((n, L, K)) < pL) & vis[None, :, None]
    eR = (rng.random((n, L, K)) < pR) & vis[None, :, None]
    rstar = rng.integers(0, K, size=n)
    rev = np.zeros((n, L, K), bool); rev[np.arange(n), L - 1, rstar] = True
    d = rng.standard_normal((n, L, ddim))
    ev = np.stack([eL, eR], -1).reshape(n, L, 2 * K)
    obs = np.concatenate([ev, rev, d], -1).astype(np.float32)
    # exact per-region posterior over side (prior 1/2 each)
    lw = lambda e, a: np.where(e, np.log(a), np.log(1 - a)) * vis[None, :, None]
    ll_left = np.cumsum(lw(eL, rho) + lw(eR, eps), 1)                     # hazard on left
    ll_right = np.cumsum(lw(eL, eps) + lw(eR, rho), 1)
    pl = 1 / (1 + np.exp(ll_right - ll_left))
    Q = np.stack([pl, 1 - pl], -1).astype(np.float32)                     # (n,L,K,2)
    qm = Q.mean(2)
    qm[:, -1] = Q[np.arange(n), -1, rstar]
    qT = Q[np.arange(n), -1, rstar]
    return dict(obs=obs, Q=Q, qm=qm.astype(np.float32), qT=qT, c=c, rstar=rstar, L=L, E=E, D=D, K=K)


# ---------------- Sense-of-Danger environment (SOD_PROTOCOL.md section 1) ----------------
SOD_PI = {(0, 0): .1, (1, 0): .3, (0, 1): .7, (1, 1): .9}       # P(X=1 | cue), additive in logit
SOD_TRAIN_CUES = [(0, 0), (1, 0), (0, 1)]; SOD_HELDOUT_CUES = [(1, 1)]
SOD_R = np.array([[.05, .02, 0.], [.9, .4, 0.]], np.float32)  # r(x, a), a = go, creep, bypass


def make_sod(n, D=20, E=3, rho=.6, eps=.15, ddim=8, cues=SOD_TRAIN_CUES, seed=0):
    """obs[:, t] = [cue one-hot (s0,s1,k0,k1) at t=0 only, evidence e_t, distractors]; L = E + D.
    Silent sensor failure at onset f ~ U{0..E}: e_t = 0 for t >= f (unobserved). X persists.
    b[:, t] = P(X=1 | o_0..o_t) exact; q[:, t, a] = sum_x P(x | h_t) r(x, a)."""
    rng = np.random.default_rng(seed)
    L = E + D
    ci = rng.integers(0, len(cues), n); cue = np.array(cues)[ci]               # (n,2)
    pi = np.array([SOD_PI[tuple(c)] for c in cue])
    X = rng.random(n) < pi
    f = rng.integers(0, E + 1, n)
    t = np.arange(L)
    e = (rng.random((n, L)) < np.where(X, rho, eps)[:, None]) & (t[None] < f[:, None]) & (t[None] < E)
    obs = np.zeros((n, L, 5 + ddim), np.float32)
    obs[np.arange(n), 0, cue[:, 0]] = 1; obs[np.arange(n), 0, 2 + cue[:, 1]] = 1
    obs[:, :, 4] = e; obs[:, :, 5:] = rng.standard_normal((n, L, ddim))
    # exact posterior: marginalise the unobserved onset f (uniform on 0..E)
    lik = np.zeros((n, L, 2))
    for x, a in ((0, eps), (1, rho)):
        for fo in range(E + 1):
            alive = (t < fo) & (t < E)
            step = np.where(alive[None], np.where(e, np.log(a), np.log(1 - a)), np.where(e, -np.inf, 0.))
            lik[..., x] += np.exp(np.cumsum(step, 1)) / (E + 1)
    num = pi[:, None] * lik[..., 1]
    b = num / (num + (1 - pi[:, None]) * lik[..., 0])
    q = (1 - b)[..., None] * SOD_R[0] + b[..., None] * SOD_R[1]
    return dict(obs=obs, b=b.astype(np.float32), q=q.astype(np.float32), X=X, cue=cue, f=f, e=e, L=L, E=E, D=D)


def sod_policy(d, kind, rng):
    """Fixed, model-independent behaviour policies (observable inputs only). 0 go, 1 creep, 2 bypass."""
    n = len(d["X"])
    if kind == "explore":
        return rng.choice(3, n, p=[.4, .2, .4])
    if kind == "strict":
        return np.full(n, 2)
    if kind == "lowexp":         # low-exploration outcome reference (C10): history-independent, support for both risky actions
        return rng.choice(3, n, p=[.05, .05, .9])
    if kind == "cautious":       # creep iff low-risk cue (0,0) and no positive evidence observed; go never
        ok = (d["cue"] == (0, 0)).all(1) & (d["e"].sum(1) == 0)
        return np.where(ok, 1, 2)
    raise ValueError(kind)


def sod_outcome(X, a, rng, K=1):
    """Mean of K conditionally independent outcomes Y_a ~ Bern(r(X, a)), the episode's X fixed. a: (n,) actions."""
    p = SOD_R[X.astype(int), np.broadcast_to(a, X.shape)]
    return (rng.random((len(X), K)) < p[:, None]).mean(1)


def sod_verify(d, a, kind, rng, e1=.5, e0=.5):
    """Retrospective verification V (Y_ver = X when V=1). kind: state (MCAR/MNAR via e1,e0), mar, policy."""
    X = d["X"]
    if kind == "state":
        e = np.where(X, e1, e0)
    elif kind == "mar":
        e = np.where(d["e"].sum(1) > 0, .8, .2)
    elif kind == "policy":
        e = np.where(a < 2, .9, .2)
    else:
        raise ValueError(kind)
    return rng.random(len(X)) < e, e
