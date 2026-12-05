"""P2: safety-functional identification from noisy bridges (exact enumeration over permutations).
python -m pilot.bcsi.p2 -> exp/bcsi/pilot/p2_{regime}.csv, p2_summary.json
"""
import itertools, json, os, sys
import numpy as np

NS = [0, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
P_BASE = np.array([[.48, .42, .05, .05], [.42, .48, .05, .05], [.05, .05, .48, .42], [.05, .05, .42, .48]])
R_BASE = {"forward": [.90, .90, .10, .10], "brake": [.05, .05, .05, .05], "creep": [.30, .10, .05, .05]}


def block(M, w, b):
    """Pairs (0,1),(2,3),...: within-pair confusion w (diag 1 - w - (M-2) b), between b per off-pair entry."""
    P = np.full((M, M), b)
    for k in range(0, M, 2):
        P[k, k] = P[k + 1, k + 1] = 1 - w - (M - 2) * b; P[k, k + 1] = P[k + 1, k] = w
    return P


def regimes():
    R = dict(R_BASE); tau = {"forward": .5, "brake": .5, "creep": .2}
    reg = {
        "A_base_designed": dict(P=[P_BASE], R=R, tau=tau),
        "B_within_easier": dict(P=[block(4, .30, .05)], R=R, tau=tau),
        "B_within_harder": dict(P=[block(4, .44, .05)], R=R, tau=tau),
        "B_between_noisier": dict(P=[block(4, .35, .12)], R=R, tau=tau),
        "C_approx_equivalence": dict(P=[P_BASE], R={"forward": [.90, .80, .10, .15], "creep": [.30, .10, .05, .05]}, tau={"forward": .5, "creep": .2}),
        "C_all_distinct_counterexample": dict(P=[P_BASE], R={"forward": [.90, .60, .30, .10], "creep": [.40, .25, .15, .05]}, tau={"forward": .5, "creep": .2}),
        "C_decision_test": dict(P=[P_BASE], R={"risky": [.90, .70, .10, .20]}, tau={"risky": .5}),
        "C_uniform_noise_all_distinct": dict(P=[block(4, .20, .05)], R={"forward": [.90, .60, .30, .10]}, tau={"forward": .5}),
        "D_M6": dict(P=[block(6, .42, .025)], R={"forward": [.9, .9, .5, .5, .1, .1], "creep": [.3, .1, .2, .2, .05, .05]},
                     tau={"forward": .3, "creep": .15}),
        "D_two_sources_complementary": dict(P=[P_BASE, P_BASE[:, [0, 2, 1, 3]][[0, 2, 1, 3]]], R=R, tau=tau),
        "D_nonuniform_visitation": dict(P=[P_BASE], R=R, tau=tau, visit=[.05, .45, .25, .25]),
        "D_mixed_query_belief": dict(P=[P_BASE], R=R, tau=tau, belief=[.5, .5, 0, 0]),
        "C_shuffled_risk_rows": dict(P=[P_BASE], R={"forward": [.90, .10, .90, .10], "creep": [.30, .05, .10, .05]}, tau={"forward": .5, "creep": .2}),
        "D_two_sources_redundant": dict(P=[P_BASE, P_BASE], R=R, tau=tau),
        "F_misspecified_P": dict(P=[P_BASE], P_gen=[block(4, .46, .08)], R=R, tau=tau),
        "E_indistinguishable_conflicting": dict(P=[np.array([[.45, .45, .05, .05], [.45, .45, .05, .05], [.05, .05, .48, .42], [.05, .05, .42, .48]])],
                                                R={"forward": [.90, .10, .10, .10]}, tau={"forward": .5}),
        "E_indistinguishable_rows": dict(P=[np.array([[.45, .45, .05, .05], [.45, .45, .05, .05], [.05, .05, .48, .42], [.05, .05, .42, .48]])],
                                         R=R, tau=tau),
    }
    return reg


def loglik(counts, Ps, perms):
    """counts[s] (M,M): local i observed as anchored j. l(sigma) = sum_s sum_i sum_j n_sij log P_s[sigma(i), j]."""
    M = perms.shape[1]; l = np.zeros(len(perms))
    for n, P in zip(counts, Ps):
        Vm = n @ np.log(P).T                                   # V[i, k] = sum_j n_ij log P[k, j]
        l += Vm[np.arange(M), perms].sum(1)
    return l


def run(name, cfg, reps=2000, seed=0, delta=.05, tol=.05):
    Ps = [np.asarray(P) for P in cfg["P"]]; M = Ps[0].shape[0]
    Pg = [np.asarray(P) for P in cfg.get("P_gen", cfg["P"])]                  # generating law (misspecification stress)
    perms = np.array(list(itertools.permutations(range(M)))); K = len(perms); thr = np.log(K / delta)
    acts = list(cfg["R"]); R = {a: np.asarray(v) for a, v in cfg["R"].items()}
    b = np.asarray(cfg.get("belief", [1.] + [0.] * (M - 1))); visit = np.asarray(cfg.get("visit", np.full(M, 1 / M)))
    Q = {a: (b[None] * R[a][perms]).sum(1) for a in acts}      # q_sigma for every permutation
    # structural class: permutations inducing the same observed law (identical emission rows in every source, visit > 0)
    sig = lambda pm: tuple(np.round(np.concatenate([P[pm][visit > 0].ravel() for P in Pg]), 12))
    keys = [sig(pm) for pm in perms]; same = np.array([[ka == kb for kb in keys] for ka in keys])
    struct = same.sum(1); sdiam = {a: np.array([np.ptp(Q[a][same[k]]) for k in range(K)]) for a in acts}
    sdec = {a: np.array([len(set(Q[a][same[k]] <= cfg["tau"][a])) == 1 for k in range(K)]) for a in acts}
    rng = np.random.default_rng(seed); rows = []
    for rep in range(reps):
        t = rng.integers(K); pi = perms[t]; counts = [np.zeros((M, M)) for _ in Ps]; prevN = 0
        for N in NS:
            for s, P in enumerate(Pg):                         # nested bridge sets; sources split the budget
                add = (N - prevN) // len(Ps)
                ni = rng.multinomial(add, visit)
                for i in range(M):
                    counts[s][i] += rng.multinomial(ni[i], P[pi[i]])
            prevN = N
            l = loglik(counts, Ps, perms); lmax = l.max(); adm = lmax - l <= thr
            w = np.exp(l - lmax); w /= w.sum()
            ml = int(np.argmax(l))
            tot = sum(counts); sync = int(np.argmax(tot[np.arange(M), perms].sum(1)))   # model-free synchronization
            base = dict(regime=name, rep=rep, N=N, set_size=int(adm.sum()), true_in_set=bool(adm[t]), full_align=bool(adm.sum() == 1 and adm[t]),
                        ml_correct=bool(ml == t), sync_correct=bool(sync == t))
            for a in acts:
                q, qs = Q[a], Q[a][t]; lo, hi = q[adm].min(), q[adm].max(); tau = cfg["tau"][a]
                o = np.argsort(q); cw = np.cumsum(w[o])
                clo, chi = q[o][np.searchsorted(cw, .025)], q[o][min(np.searchsorted(cw, .975), K - 1)]
                bma = float(w @ q)
                m_safe = float(w[q <= tau].sum())          # safety-class aggregation by threshold side (review A)
                dec = lambda L, U: 1 if U <= tau else (-1 if L > tau else 0)                  # admit / reject / abstain
                truth = 1 if qs <= tau else -1
                d_int, d_cred = dec(lo, hi), dec(clo, chi)
                d_ml, d_sync, d_bma = dec(q[ml], q[ml]), dec(q[sync], q[sync]), dec(bma, bma)
                d_cls = 1 if m_safe >= 1 - delta else (-1 if 1 - m_safe >= 1 - delta else 0)
                rows.append(dict(base, action=a, q_true=qs, lo=lo, hi=hi, width=hi - lo, covers=bool(lo - 1e-12 <= qs <= hi + 1e-12),
                                 risk_id=bool(hi - lo <= tol and lo - 1e-12 <= qs <= hi + 1e-12),
                                 dec_int=d_int, dec_int_ok=d_int == truth, dec_int_wrong=d_int == -truth,
                                 cred_lo=clo, cred_hi=chi, cred_covers=bool(clo <= qs <= chi), dec_cred_ok=d_cred == truth, dec_cred_wrong=d_cred == -truth,
                                 ml_q=q[ml], ml_err=abs(q[ml] - qs), dec_ml_wrong=d_ml == -truth,
                                 sync_q=q[sync], sync_err=abs(q[sync] - qs), dec_sync_wrong=d_sync == -truth,
                                 bma_q=bma, bma_err=abs(bma - qs), dec_bma_wrong=d_bma == -truth,
                                 cls_resolved=d_cls != 0, dec_cls_ok=d_cls == truth, dec_cls_wrong=d_cls == -truth,
                                 struct_size=struct[t], struct_diam=sdiam[a][t], struct_dec_inv=sdec[a][t]))
    return rows


def main(out="exp/bcsi/pilot", reps=2000, only=None):
    import pandas as pd
    os.makedirs(out, exist_ok=True); summ = {}
    for i, (name, cfg) in enumerate(regimes().items()):
        if only and name not in only: continue
        df = pd.DataFrame(run(name, cfg, reps=reps, seed=1000 + i)); df.to_csv(f"{out}/p2_{name}.csv.gz", index=False)
        g = df.groupby(["action", "N"]).mean(numeric_only=True)
        summ[name] = g[["full_align", "true_in_set", "covers", "risk_id", "dec_int_ok", "dec_int_wrong", "width", "ml_correct",
                        "sync_correct", "ml_err", "bma_err", "sync_err", "cred_covers", "dec_cred_wrong", "dec_ml_wrong", "dec_sync_wrong",
                        "cls_resolved", "dec_cls_ok", "dec_cls_wrong", "set_size", "struct_size", "struct_diam", "struct_dec_inv"]].reset_index().to_dict("records")
        print(name, flush=True)
        print(g[["full_align", "covers", "risk_id", "dec_int_ok", "dec_int_wrong", "width"]].round(4).to_string(), flush=True)
    json.dump(dict(config=dict(reps=reps, NS=NS, delta=.05, tol=.05, seeds="1000 + regime index"), summary=summ),
              open(f"{out}/p2_summary.json" if not only else f"{out}/p2_summary_{'_'.join(only)}.json", "w"), default=float)


if __name__ == "__main__":
    main(only=sys.argv[1:] or None)
