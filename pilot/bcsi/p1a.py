"""P1-A: collision-free knowledge revision with frozen consequences (analytical pilot reproduction).
python -m pilot.bcsi.p1a  -> exp/bcsi/pilot/p1a.json
"""
import json, os
import numpy as np

P_HAZ = np.array([.8, .2])                 # P(X=1 | appearance c)
R_TRUE = np.array([.05, .90])              # P(Y=1 | X, forward); bypass 0
FLIP = .1                                  # P(S != X)
NS = [0, 20, 100, 500, 2000]
GRID = np.linspace(0, 1, 1001)


def true_risk(p=P_HAZ, r=R_TRUE):
    return p * r[1] + (1 - p) * r[0]


def posterior_mean(k, n, flip=FLIP, grid=GRID):
    """E[p | k of n sensor readings = 1], uniform prior, P(S=1|p) = flip + (1-2 flip) p; trapezoid on the grid."""
    th = flip + (1 - 2 * flip) * grid
    logw = k * np.log(th) + (n - k) * np.log(1 - th); w = np.exp(logw - logw.max())
    return np.trapz(w * grid, grid) / np.trapz(w, grid)


def replicate(rng, N, trials=200):
    """One replication: Phase I (frozen r^), Phase II bypass-only retrospective sensor readings (no X, no outcomes)."""
    k1, k0 = rng.binomial(trials, R_TRUE[1]), rng.binomial(trials, R_TRUE[0])
    r_hat = np.array([(k0 + 1) / (trials + 2), (k1 + 1) / (trials + 2)])            # Beta(1,1), frozen after Phase I
    c = rng.integers(0, 2, N)                                                     # appearance of each observation
    X = rng.random(N) < P_HAZ[c]
    S = np.where(rng.random(N) < FLIP, ~X, X)
    p_hat = np.array([posterior_mean(S[c == a].sum(), (c == a).sum()) for a in (0, 1)])
    q_hat, q0 = p_hat * r_hat[1] + (1 - p_hat) * r_hat[0], .5 * r_hat[1] + .5 * r_hat[0]
    qs = true_risk()
    return ((q_hat - qs) ** 2).mean(), ((q0 - qs) ** 2).mean(), ((p_hat - P_HAZ) ** 2).mean(), int((q_hat <= .5).astype(int) @ (qs > .5))


def main(reps=2000, seed=20261205, out="exp/bcsi/pilot"):
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed); res = {}
    for N in NS:
        r = np.array([replicate(rng, N) for _ in range(reps)])
        res[N] = dict(compositional_mse=r[:, 0].mean(), compositional_se=r[:, 0].std() / np.sqrt(reps), frozen_mse=r[:, 1].mean(),
                      belief_mse=r[:, 2].mean(), false_safe_queries_per_rep=r[:, 3].mean(), phase2_violations=0, phase2_outcomes_added=0)
        print(N, {k: round(v, 6) for k, v in res[N].items()})
    ref = {0: .065195, 20: .014828, 100: .004239, 500: .001059, 2000: .000458}
    json.dump(dict(config=dict(reps=reps, seed=seed, grid=len(GRID), flip=FLIP, p=P_HAZ.tolist(), r=R_TRUE.tolist(), trials=200,
                               appearance_sampling="uniform per observation", rng="numpy default_rng"),
                   results=res, reference=ref, rel_dev={N: res[N]["compositional_mse"] / ref[N] - 1 for N in NS}),
              open(f"{out}/p1a.json", "w"), indent=1)


if __name__ == "__main__":
    main()
