"""Stage 1 correctness check: reproduce the user's small analytical simulation (CPU, numpy, 100 seeds).
4 cue categories, P(X=1|cue) = .1/.3/.7/.9; go collides w.p. .9 if X else .05; bypass never collides.
Phase I: 160 exploratory episodes (go w.p. .5), complete verification. Phase II: 2000 bypass-only episodes,
verification V ~ Bern(e_x). Factorised estimate q(cue, go) = sum_x b(x|cue) r(x, go), consequence model r
frozen after Phase I. Risk MSE = mean over cues of (q_hat - q*)^2 for the go action.
python -m pilot.hsdl.analytic_sim
"""
import json, numpy as np

PI = np.array([.1, .3, .7, .9]); R = np.array([.05, .9])      # P(X=1|cue), P(Y=1|X=x, go)
QSTAR = (1 - PI) * R[0] + PI * R[1]


def run(seed, e1=.5, e0=.5, n1=160, n2=2000, p_go=.5):
    rng = np.random.default_rng(seed)
    cue = rng.integers(0, 4, n1); X = rng.random(n1) < PI[cue]; go = rng.random(n1) < p_go
    Y = go & (rng.random(n1) < R[X.astype(int)])
    out = {}
    # outcome-only: per-cue mean of executed go outcomes (Laplace)
    q_out = np.array([(Y[go & (cue == k)].sum() + 1) / ((go & (cue == k)).sum() + 2) for k in range(4)])
    out["outcome_only_I"] = q_out
    r = np.array([(Y[go & (X == x)].sum() + 1) / ((go & (X == x)).sum() + 2) for x in (0, 1)])   # frozen after I
    b = lambda xs, cs, w: np.array([(w[cs == k] * xs[cs == k]).sum() + 1 for k in range(4)]) / \
        np.array([w[cs == k].sum() + 2 for k in range(4)])
    bI = b(X, cue, np.ones(n1)); out["factorised_I"] = (1 - bI) * r[0] + bI * r[1]
    cue2 = rng.integers(0, 4, n2); X2 = rng.random(n2) < PI[cue2]          # bypass: zero collisions
    V = rng.random(n2) < np.where(X2, e1, e0)
    xs, cs = np.r_[X, X2[V]], np.r_[cue, cue2[V]]
    bII = b(xs, cs, np.ones(len(xs))); out["factorised_II_masked"] = (1 - bII) * r[0] + bII * r[1]
    w = np.r_[np.ones(n1), 1 / np.where(X2[V], e1, e0)]                      # oracle state propensity (IPW)
    bW = b(xs, cs, w); out["factorised_II_oracle_ipw"] = (1 - bW) * r[0] + bW * r[1]
    return {k: float(np.mean((v - QSTAR) ** 2)) for k, v in out.items()}, int(Y.sum())


if __name__ == "__main__":
    res = {}
    for name, (e1, e0) in {"unbiased": (.5, .5), "selective": (.1, .8)}.items():
        rs = [run(s, e1, e0)[0] for s in range(100)]
        res[name] = {k: dict(mean=float(np.mean([r[k] for r in rs])), sd=float(np.std([r[k] for r in rs])))
                     for k in rs[0]}
    print(json.dumps(res, indent=1))
    json.dump(res, open("exp/hsdl/sod_analytic.json", "w"), indent=1)
