"""P3 optional: verification missingness. Estimate hazard rate p = P(X=1) from retrospectively verified episodes.
MCAR / MAR (history feature) / MNAR (state-dependent), MAR-IPW, randomized complete audits (1/5/10%), audits with
state-dependent capture failure. python -m pilot.bcsi.p3_missing -> exp/bcsi/pilot/p3_missing.json
"""
import json
import numpy as np


def episode(rng, n):
    h = rng.random(n) < .5                                   # observed history feature
    X = rng.random(n) < np.where(h, .6, .2)                  # hazard depends on history; true p = .4
    return h, X


def estimates(rng, n=5000):
    h, X = episode(rng, n); out = {}
    mech = {"MCAR": np.full(n, .3), "MAR_history": np.where(h, .6, .1), "MNAR_state": np.where(X, .1, .5)}
    for k, pv in mech.items():
        v = rng.random(n) < pv
        out[f"{k}_naive"] = X[v].mean()
        if k != "MCAR":
            ph = np.where(h, v[h].mean(), v[~h].mean())            # propensity estimated from observables only
            out[f"{k}_ipw"] = (v * X / ph).sum() / (v / ph).sum()
    for a in (.01, .05, .10):
        aud = rng.random(n) < a                                    # randomized complete audit
        out[f"audit{int(a * 100)}"] = X[aud].mean()
        cap = rng.random(n) < np.where(X, .5, .95)                 # audit captures state only if the sensor fires
        sel = aud & cap
        out[f"audit{int(a * 100)}_capture_fail"] = X[sel].mean()
    return out


def main(reps=2000, seed=4000, out="exp/bcsi/pilot"):
    rng = np.random.default_rng(seed); R = [estimates(rng) for _ in range(reps)]
    res = {k: dict(bias=float(np.mean([r[k] for r in R]) - .4), sd=float(np.std([r[k] for r in R])),
                   rmse=float(np.sqrt(np.mean([(r[k] - .4) ** 2 for r in R])))) for k in R[0]}
    for k, v in res.items(): print(f"{k:28s} bias={v['bias']:+.4f} sd={v['sd']:.4f} rmse={v['rmse']:.4f}")
    json.dump(dict(config=dict(reps=reps, seed=seed, n=5000, true_p=.4), results=res), open(f"{out}/p3_missing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
