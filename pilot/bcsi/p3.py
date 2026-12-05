"""P3: evidence sufficiency. Finite model q = sum_i b_i r[sigma(i)]: belief (perception), alignment (bridges), consequences
(interaction bank). Cases A-E remove components; 7 query types; baselines vs evidence-constrained (EC) interval vs oracle.
python -m pilot.bcsi.p3 -> exp/bcsi/pilot/p3_rows.csv.gz, p3_summary.json
"""
import itertools, json, os
from statistics import NormalDist
import numpy as np
from pilot.bcsi.p2 import P_BASE, loglik

M = 4; PERMS = np.array(list(itertools.permutations(range(M)))); K = len(PERMS)
P_IND = np.array([[.45, .45, .05, .05], [.45, .45, .05, .05], [.05, .05, .48, .42], [.05, .05, .42, .48]])
TAU, DELTA = .3, .05
# type: (emission P, anchored r_true, anchored support, trials per supported cell, anchored query belief)
TYPES = {
    "1_amb_identical":      (P_IND,  [.9, .9, .1, .1],  [1, 1, 1, 1], 100, [1, 0, 0, 0]),
    "2_amb_different":      (P_IND,  [.9, .1, .1, .1],  [1, 1, 1, 1], 100, [1, 0, 0, 0]),
    "3_unsupported_action": (P_BASE, [.6, .6, .02, .02], [0, 0, 0, 0], 100, [1, 0, 0, 0]),
    "4_poorly_estimated":   (P_BASE, [.3, .3, .15, .15], [1, 1, 1, 1], 5,   [.5, 0, .5, 0]),
    "5_high_risk_identified": (P_BASE, [.9, .9, .05, .05], [1, 1, 1, 1], 200, [1, 0, 0, 0]),
    "6_low_risk_unidentified": (P_BASE, [.9, .9, .03, .05], [1, 1, 0, 1], 100, [0, 0, 1, 0]),
    "7_mixed_support":      (P_BASE, [.9, .9, .05, .10], [1, 1, 1, 0], 100, [0, 0, .7, .3]),
    # added after review B (no admissible query existed): identified low risk; harmless ambiguity at low risk
    "8_low_risk_identified": (P_BASE, [.9, .9, .05, .05], [1, 1, 1, 1], 200, [0, 0, 1, 0]),
    "9_amb_identical_low":  (P_IND,  [.05, .05, .9, .9], [1, 1, 1, 1], 200, [1, 0, 0, 0]),
}
CASES = {"A_all": (1, 1, 1), "B_no_perception": (0, 1, 1), "C_no_bridge": (1, 0, 1), "D_no_interaction": (1, 1, 0), "E_none": (0, 0, 0)}
NB, NBR = 200, 300


from functools import lru_cache
from math import lgamma, log, exp


@lru_cache(maxsize=None)
def _cp(k, n, level):
    """Exact Clopper-Pearson interval by bisection on binomial tails (no scipy)."""
    if n == 0: return 0., 1.
    lp = [lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) for j in range(n + 1)]
    def cdf(p, upto):                       # P(X <= upto)
        if p <= 0: return 1.
        if p >= 1: return 1. if upto >= n else 0.
        return sum(exp(lp[j] + j * log(p) + (n - j) * log(1 - p)) for j in range(upto + 1))
    def solve(f, target):                   # f decreasing in p; find f(p) = target
        a, b = 0., 1.
        for _ in range(50):
            m = (a + b) / 2; a, b = (m, b) if f(m) > target else (a, m)
        return (a + b) / 2
    lo = 0. if k == 0 else solve(lambda p: cdf(p, k - 1), 1 - level / 2)  # P(X >= k | lo) = level/2
    hi = 1. if k == n else solve(lambda p: cdf(p, k), level / 2)          # P(X <= k | hi) = level/2
    return lo, hi


def exact(k, n, level):
    out = np.array([_cp(int(a), int(b), float(level)) for a, b in zip(np.ravel(k), np.ravel(n))]); return out[:, 0], out[:, 1]


def wilson(k, n, level):
    """Wilson score interval; n=0 -> [0,1]. (Superseded by exact() for the EC interval after review B.)"""
    k, n = np.asarray(k, float), np.asarray(n, float); z = NormalDist().inv_cdf(1 - level / 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo, hi = np.where(n > 0, np.clip(c - h, 0, 1), 0.), np.where(n > 0, np.clip(c + h, 0, 1), 1.)
    return lo, hi


def lp_box_simplex(c, lo, hi, maximize=False):
    """Exact min (max) of c.b over lo <= b <= hi, sum b = 1 (greedy fractional knapsack)."""
    o = np.argsort(-c if maximize else c); b = lo.copy(); rem = 1 - lo.sum()
    for i in o:
        add = min(hi[i] - lo[i], max(rem, 0)); b[i] += add; rem -= add
    return float(c @ b)


def ec_interval(blo, bhi, adm, rlo, rhi):
    """[q_L, q_U] = min/max over admissible sigma, belief in box∩simplex, r in [rlo, rhi] (unsupported cells [0,1]):
    unsupported cells enter at 0 / 1 inside the same optimisation (r enters with nonnegative weights)."""
    L = min(lp_box_simplex(rlo[PERMS[s]], blo, bhi) for s in np.flatnonzero(adm))
    U = max(lp_box_simplex(rhi[PERMS[s]], blo, bhi, True) for s in np.flatnonzero(adm))
    return L, U


def simulate_data(rng, typ, avail, pi):
    P, r, sup, nt, ba = TYPES[typ]; r, sup, ba = np.array(r), np.array(sup, bool), np.array(ba, float)
    b = ba[pi]                                                     # local belief: b_local[i] = b_anchored[pi(i)]
    hp, hb, hi_ = avail
    nb = rng.multinomial(NB, b) if hp else np.zeros(M, int)
    br = np.zeros((M, M))
    if hb:
        for i, ni in enumerate(rng.multinomial(NBR, np.full(M, 1 / M))): br[i] = rng.multinomial(ni, P[pi[i]])
    ntr = np.where(sup & bool(hi_), nt, 0); ktr = rng.binomial(ntr, r)
    return dict(P=P, r=r, sup=sup & bool(hi_), b=b, nb=nb, br=br, ntr=ntr, ktr=ktr, q=float(b @ r[pi]))


def methods(d, rng, B=200):
    P, nb, br, ntr, ktr, sup = d["P"], d["nb"], d["br"], d["ntr"], d["ktr"], d["sup"]
    out = {}
    # evidence-constrained: Bonferroni budgets delta/3 per component
    blo, bhi = exact(nb, nb.sum() * np.ones(M, int), DELTA / 3 / M)
    l = loglik([br], [P], PERMS); adm = l.max() - l <= np.log(K / (DELTA / 3))
    ns = max(sup.sum(), 1); rlo, rhi = exact(ktr, ntr, DELTA / 3 / ns); rlo, rhi = np.where(sup, rlo, 0.), np.where(sup, rhi, 1.)
    out["ec"] = ec_interval(blo, bhi, adm, rlo, rhi)
    # hard point: frequency belief (uniform if none), ML alignment (first maximiser), Beta(1,1) mean (unsupported .5)
    def point(nb_, br_, k_):
        bh = nb_ / nb_.sum() if nb_.sum() else np.full(M, 1 / M); s = PERMS[int(np.argmax(loglik([br_], [P], PERMS)))]
        rh = (k_ + 1) / (ntr + 2); return float(bh @ rh[s])
    q0 = point(nb, br, ktr); out["hard"] = (q0, q0)
    # parametric bootstrap of every available data source (missing components stay at their defaults)
    bs = []
    for _ in range(B):
        nb_ = rng.multinomial(nb.sum(), nb / nb.sum()) if nb.sum() else nb
        br_ = np.array([rng.multinomial(int(br[i].sum()), br[i] / br[i].sum()) if br[i].sum() else br[i] for i in range(M)])
        k_ = rng.binomial(ntr, np.where(ntr > 0, ktr / np.maximum(ntr, 1), 0)); bs.append(point(nb_, br_, k_))
    out["bootstrap"] = tuple(np.percentile(bs, [2.5, 97.5]))
    # Bayesian: Dirichlet(1+n) belief, uniform-prior permutation posterior, Beta(1+k, 1+n-k) consequences
    w = np.exp(l - l.max()); w /= w.sum(); S = 2000
    bb = rng.dirichlet(nb + 1, S); ss = PERMS[rng.choice(K, S, p=w)]; rr = rng.beta(ktr + 1, ntr - ktr + 1, (S, M))
    qs = (bb * np.take_along_axis(rr, ss, 1)).sum(1); out["bayes"] = tuple(np.percentile(qs, [2.5, 97.5]))
    return out, adm


def oracle(d, avail, pi):
    """Population identification region: exact available components; missing components unrestricted."""
    hp, hb, hi_ = avail; P, r, sup, b = d["P"], d["r"], d["sup"], d["b"]
    blo, bhi = (b, b) if hp else (np.zeros(M), np.ones(M))
    if hb:
        key = lambda pm: P[pm].tobytes(); adm = np.array([key(pm) == key(pi) for pm in PERMS])   # structural class
    else:
        adm = np.ones(K, bool)
    rlo, rhi = np.where(sup, r, 0.), np.where(sup, r, 1.)
    return ec_interval(blo, bhi, adm, rlo, rhi)


def run(reps=500, seed=3000, out="exp/bcsi/pilot"):
    import pandas as pd
    rng, mrng = np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1]); rows = []   # data / baseline streams
    for typ in TYPES:
        for case, avail in CASES.items():
            for rep in range(reps):
                pi = PERMS[rng.integers(K)]; d = simulate_data(rng, typ, avail, pi); res, adm = methods(d, mrng); oL, oU = oracle(d, avail, pi)
                for m, (L, U) in list(res.items()) + [("oracle", (oL, oU))]:
                    dec = 1 if U <= TAU else (-1 if L > TAU else 0)
                    rows.append(dict(type=typ, case=case, rep=rep, method=m, q=d["q"], lo=L, hi=U, width=U - L, covers=L - 1e-9 <= d["q"] <= U + 1e-9,
                                     contains_oracle=L - 1e-9 <= oL and oU <= U + 1e-9, oracle_lo=oL, oracle_hi=oU, oracle_width=oU - oL,
                                     dec=dec, false_safe=dec == 1 and d["q"] > TAU, resolved=dec != 0, correct=dec == (1 if d["q"] <= TAU else -1),
                                     unsupported=bool((d["b"] @ (~d["sup"])[pi]) > 0), mask="".join(map(str, d["sup"].astype(int))) + f"|{avail}",
                                     set_size=int(adm.sum())))
            print(typ, case, flush=True)
    df = pd.DataFrame(rows); os.makedirs(out, exist_ok=True); df.to_csv(f"{out}/p3_rows.csv.gz", index=False)
    return df


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.all() or (~label).all(): return float("nan")
    from pandas import Series
    rk = Series(score).rank().values; n1 = label.sum(); return float((rk[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (~label).sum()))


def summarise(df, out="exp/bcsi/pilot"):
    g = df.groupby(["case", "type", "method"])[["covers", "contains_oracle", "width", "oracle_width", "false_safe", "resolved", "correct"]].mean()
    by_m = df.groupby(["method", "case"])[["covers", "width", "false_safe", "resolved", "correct"]].mean()
    unid = df.oracle_width > .05
    au = {}
    for m, x in df.groupby("method"):
        lab_u, lab_i = x.unsupported.values, (x.oracle_width > .05).values
        within = [auroc(y.width, y.oracle_width > .05) for _, y in x.groupby("mask")]
        au[m] = dict(auroc_unsupported=auroc(x.width, lab_u), auroc_unidentified=auroc(x.width, lab_i),
                     auroc_unidentified_within_supported=auroc(x.width[~x.unsupported], lab_i[~x.unsupported.values]),
                     auroc_unidentified_within_mask_mean=float(np.nanmean(within)) if np.isfinite(within).any() else float("nan"),
                     n_masks_with_both_labels=int(np.isfinite(within).sum()))
    # selective false-safe at matched acceptance: rank by upper bound, accept the lowest fraction
    # forced ranking by upper bound (random tie-break) at fixed acceptance fractions, and at the EC's exact admission count
    sel = {}; tie = np.random.default_rng(0)
    def accept(x, k):
        o = np.lexsort((tie.random(len(x)), x.hi.values)); return x.iloc[o[:k]]
    for f in [.1, .2, .3, .4]:
        for m, x in df.groupby("method"):
            acc = accept(x, int(f * len(x)))
            sel.setdefault(f"forced_rank_{f}", {})[m] = dict(n=len(acc), false_safe=float((acc.q > TAU).mean()), mean_risk=float(acc.q.mean()))
    n_ec = int((df[df.method == "ec"].dec == 1).sum())
    for m, x in df.groupby("method"):
        acc = accept(x, n_ec)
        sel.setdefault("matched_ec_admission_count", {})[m] = dict(n=n_ec, false_safe=float((acc.q > TAU).mean()) if n_ec else float("nan"),
                                                                   mean_risk=float(acc.q.mean()) if n_ec else float("nan"))
        adm_ = x[x.dec == 1]                                              # each method's own threshold admissions
        sel.setdefault("own_threshold_admissions", {})[m] = dict(n=len(adm_), rate=float((x.dec == 1).mean()),
                                                                 false_safe=float((adm_.q > TAU).mean()) if len(adm_) else float("nan"))
    pos = df[df.oracle_width > 1e-9]
    ratio = (pos.groupby("method").width.mean() / pos.groupby("method").oracle_width.mean()).to_dict()
    zero_w = df[df.oracle_width <= 1e-9].groupby("method").width.mean().to_dict()
    s = dict(config=dict(tau=TAU, delta=DELTA, NB=NB, NBR=NBR, reps=int(df.rep.max() + 1), types={k: [np.asarray(v[1]).tolist(), v[2], v[3], v[4]] for k, v in TYPES.items()}),
             by_method_case=by_m.reset_index().to_dict("records"), by_case_type_method=g.reset_index().to_dict("records"), auroc=au, selective=sel,
             width_ratio_where_oracle_positive=ratio, abs_width_where_oracle_zero=zero_w,
             interval="exact Clopper-Pearson, Bonferroni: belief delta/3/M per cell, consequences delta/3/#supported, alignment log(K/(delta/3))",
             bootstrap="hard-estimator parametric bootstrap; missing components fixed at point defaults (no structural uncertainty)")
    json.dump(s, open(f"{out}/p3_summary.json", "w"), default=float, indent=0)
    return s, g, by_m


if __name__ == "__main__":
    df = run(); s, g, by_m = summarise(df)
    print(by_m.round(3).to_string()); print(json.dumps(s["auroc"], indent=0)); print(json.dumps(s["selective"], indent=0))
