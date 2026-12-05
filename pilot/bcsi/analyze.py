"""Tables + figures from raw outputs in exp/bcsi/pilot. python -m pilot.bcsi.analyze -> exp/bcsi/pilot/report/"""
import glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

IN = "exp/bcsi/pilot"; OUT = f"{IN}/report"
C = {"frozen": "#8c8c8c", "bayes": "#1f4e79", "deepsets": "#d98c1f", "transformer": "#b03a2e", "structured": "#2e8b57", "negctrl_pooled_action_replay": "#7d3c98", "bayes_trainlaw": "#5dade2", "structured_learned_decoder": "#82c99a",
     "full": "#555555", "risk": "#1f77b4", "dec": "#2ca02c", "forward": "#b03a2e", "creep": "#d98c1f", "brake": "#1f4e79", "risky": "#7d3c98"}


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=180); fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig)


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h


def cross(s, lvl=.8):
    s = s.sort_index(); ok = s[s >= lvl]; return int(ok.index[0]) if len(ok) else np.inf


def p2_tables():
    rows = []; curves = {}
    for f in sorted(glob.glob(f"{IN}/p2_*.csv.gz")):
        name = f.split("p2_")[1][:-7]; df = pd.read_csv(f); g = df.groupby(["action", "N"]).mean(numeric_only=True); curves[name] = (g, df.rep.nunique())
        for a in df.action.unique():
            x = g.loc[a]; n = df.rep.nunique()
            lo_cov = min(wilson(v, n)[1] for v in x.covers)       # Wilson upper bound of the worst N
            zb = 3.9                                              # ~ two-sided Bonferroni over 17 regimes x 10 N x <=3 actions (alpha=.05/510)
            lo_cov_b = min(wilson(v, n, zb)[1] for v in x.covers)
            rows.append(dict(regime=name, action=a, full_80=cross(x.full_align), risk_80=cross(x.risk_id), dec_80=cross(x.dec_int_ok),
                             cls_dec_80=cross(x.dec_cls_ok), min_cov=x.covers.min(), min_cov_wilson_upper=lo_cov, min_cov_wilson_upper_bonf=lo_cov_b, coverage_fail=lo_cov < .95, min_set_cov=x.true_in_set.min(),
                             max_wrong_dec_int=x.dec_int_wrong.max(), max_wrong_dec_ml=x.dec_ml_wrong.max(), max_wrong_dec_bma=x.dec_bma_wrong.max(),
                             max_wrong_dec_cred=x.dec_cred_wrong.max(), max_wrong_dec_cls=x.dec_cls_wrong.max(), max_wrong_dec_sync=x.dec_sync_wrong.max(),
                             struct_size=x.struct_size.mean(), struct_diam=x.struct_diam.mean(), struct_dec_inv=x.struct_dec_inv.mean()))
    t = pd.DataFrame(rows); t.to_csv(f"{OUT}/p2_crossings.csv", index=False)
    return t, curves


def outcome_B(t):
    """Pre-registered: meaningful regimes exclude A_base_designed and C_all_distinct_counterexample; per regime the
    query is 'early' if min(risk_80, dec_80) <= full_80 / 2 for any non-trivial action (brake excluded: constant risk)."""
    x = t[(~t.regime.isin(["A_base_designed", "C_all_distinct_counterexample", "F_misspecified_P"])) & (t.action != "brake")].copy()
    x["first_id"] = x[["risk_80", "dec_80"]].min(1)
    x["early"] = np.isfinite(x.first_id) & (x.first_id <= x.full_80 / 2)          # censored identification is never early
    per = pd.DataFrame({"any_action_early": x.groupby("regime").early.any(), "all_actions_early": x.groupby("regime").early.all()}); return per, x


def fig_p2(curves):
    g, n = curves["A_base_designed"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (a, lab) in enumerate([("forward", "forward"), ("creep", "creep")]):
        x = g.loc[a]; N = np.array(x.index); Nx = np.where(N == 0, 10, N)
        for col, key, nm in [("full_align", "full", "complete alignment (|C_B|=1)"), ("risk_id", "risk", "risk identified (width ≤ .05, covers)"),
                             ("dec_int_ok", "dec", "decision identified (τ)")]:
            lo, hi = wilson(x[col].values, n); ax[k].plot(Nx, x[col], "o-", color=C[key], label=nm, ms=4); ax[k].fill_between(Nx, lo, hi, color=C[key], alpha=.2)
        ax[k].set_xscale("log"); ax[k].set_xlabel("bridge observations N (N=0 plotted at 10)"); ax[k].set_ylabel("probability"); ax[k].set_title(f"P2-A designed case: {lab} query")
        ax[k].set_ylim(-.02, 1.02); ax[k].grid(alpha=.3)
    ax[0].legend(fontsize=8, loc="center right"); fig.suptitle(f"Fig 3. Safety-functional vs complete identification ({n} reps/N, δ=.05, 95% Wilson bands)", fontsize=10)
    save(fig, "fig3_safety_functional_identification")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x0 = g
    for a in ["forward", "creep", "brake"]:
        x = x0.loc[a]; N = np.array(x.index); Nx = np.where(N == 0, 10, N); lo, hi = wilson(x.risk_id.values, n)
        ax[0].plot(Nx, x.risk_id, "o-", color=C[a], label=a, ms=4); ax[0].fill_between(Nx, lo, hi, color=C[a], alpha=.2)
    x = x0.loc["forward"]; ax[0].plot(Nx, x.full_align, "k--", label="complete alignment"); ax[0].set_title("P2-A: risk identification by action")
    gd, nd = curves["C_decision_test"]; x = gd.loc["risky"]
    for col, key, nm in [("full_align", "full", "complete alignment"), ("risk_id", "risk", "risk identified"), ("dec_int_ok", "dec", "decision identified (τ=.5)")]:
        lo, hi = wilson(x[col].values, nd); ax[1].plot(Nx, x[col], "o-", color=C[key], label=nm, ms=4); ax[1].fill_between(Nx, lo, hi, color=C[key], alpha=.2)
    ax[1].set_title("Decision test r=[.9,.7,.1,.2], τ=.5")
    for a_ in ax: a_.set_xscale("log"); a_.set_xlabel("bridge observations N (N=0 at 10)"); a_.set_ylabel("probability"); a_.legend(fontsize=8); a_.grid(alpha=.3)
    fig.suptitle(f"Fig 4. Action-dependent evidence requirements ({n} reps/N)", fontsize=10); save(fig, "fig4_action_dependent")


def fig_p2_robust(t):
    x = t[t.action != "brake"].copy(); x["label"] = x.regime + " / " + x.action
    fig, ax = plt.subplots(figsize=(9, 7.5)); y = np.arange(len(x)); cap = 2e4
    f = lambda v: np.where(np.isinf(v), cap, np.maximum(v, 10))
    ax.scatter(f(x.full_80), y, marker="s", color=C["full"], label="complete alignment"); ax.scatter(f(x.risk_80), y, marker="o", color=C["risk"], label="risk (≤.05)")
    ax.scatter(f(x.dec_80), y, marker="^", color=C["dec"], label="decision")
    ax.set_yticks(y); ax.set_yticklabels(x.label, fontsize=7); ax.set_xscale("log"); ax.axvline(cap, color="k", lw=.5)
    ax.set_xlabel("bridges needed for 80% identification (right edge = not reached by 10000; N=0 shown at 10)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title("Fig 3b. P2-B robustness: 80% identification crossings (2000 reps)", fontsize=10); save(fig, "fig3b_p2_robustness")


def p1():
    a = json.load(open(f"{IN}/p1a.json")); R = []
    for f in sorted(glob.glob(f"{IN}/p1b/s*.json")):
        d = json.load(open(f))
        for k, v in d["results"].items():
            split, N = k.split("|")
            for m, mt in v.items():
                if isinstance(mt, dict) and "mse" in mt: R.append(dict(seed=d["seed"], split=split, N=int(N), method=m, **mt))
                if m == "drift":
                    for mm, mt2 in mt.items(): R.append(dict(seed=d["seed"], split=split + "_drift", N=int(N), method=mm, **mt2))
    b = pd.DataFrame(R)
    if len(b): b.to_csv(f"{OUT}/p1b_long.csv", index=False)
    return a, b


def fig_p1(a, b):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9)); N = np.array([int(k) for k in a["results"]]); Nx = np.where(N == 0, 10, N)
    mse = [a["results"][str(n)]["compositional_mse"] for n in N]; se = [a["results"][str(n)]["compositional_se"] for n in N]
    ax[0].errorbar(Nx, mse, yerr=1.96 * np.array(se), fmt="o-", color=C["bayes"], label="exact Bayesian composition (frozen r̂)")
    ax[0].plot(Nx, [a["results"][str(n)]["frozen_mse"] for n in N], "s--", color=C["frozen"], label="frozen baseline")
    ax[0].plot(Nx, list(a["reference"].values()), "x", color="k", label="prior reference values")
    ax[0].set_title(f"P1-A analytical ({a['config']['reps']} reps, seed {a['config']['seed']})")
    if len(b):
        x = b[b.split == "test_heldout"]
        for m in ["frozen", "negctrl_pooled_action_replay", "bayes", "bayes_trainlaw", "deepsets", "transformer", "structured"]:
            y = x[x.method == m].groupby("N").mse; mu, sd, k = y.mean(), y.std(), y.count()
            NN = np.where(mu.index == 0, 10, mu.index)
            ax[1].errorbar(NN, mu, yerr=1.96 * sd / np.sqrt(k), fmt="o-", ms=4, color=C[m], label=m.replace("_", " "))
        ax[1].set_title(f"P1-B held-out combination ({int(x.seed.nunique())} seeds × 5000 tasks)")
    for a_ in ax: a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel("retrospective observations N (N=0 at 10)"); a_.set_ylabel("conditional-risk MSE"); a_.grid(alpha=.3); a_.legend(fontsize=7)
    fig.suptitle("Fig 2. Collision-free knowledge revision (Phase II: bypass only, 0 violations, interaction bank frozen)", fontsize=10)
    save(fig, "fig2_knowledge_revision")


def fig_p1_learned(b):
    if not len(b): return
    fig, ax = plt.subplots(1, 3, figsize=(14, 4)); ms = ["frozen", "bayes", "bayes_trainlaw", "deepsets", "transformer", "structured", "structured_learned_decoder"]
    for k, (split, col, lab) in enumerate([("test_heldout", "mse", "held-out MSE"), ("test_heldout", "false_safe", "held-out false-safe rate (τ=.5)"),
                                           ("test_in", "mse", "in-distribution MSE")]):
        x = b[(b.split == split) & (b.N == 500)]
        mu = [x[x.method == m][col].mean() for m in ms]; ci = [1.96 * x[x.method == m][col].std() / np.sqrt(max(x[x.method == m][col].count(), 1)) for m in ms]
        ax[k].bar(range(len(ms)), mu, yerr=ci, color=[C[m] for m in ms]); ax[k].set_xticks(range(len(ms))); ax[k].set_xticklabels([m.replace("_", "\n", 1) for m in ms], rotation=0, fontsize=7)
        for s in sorted(x.seed.unique()):
            ax[k].plot(range(len(ms)), [x[(x.method == m) & (x.seed == s)][col].mean() for m in ms], ".", color="k", ms=3)
        ax[k].set_title(f"{lab}, N=500", fontsize=9)
    fig.suptitle(f"Fig 6. P1-B learned comparison (bars: mean ± 95% CI over {b.seed.nunique()} seeds; dots: seeds)", fontsize=10); save(fig, "fig6_learned_comparison")


def p3():
    df = pd.read_csv(f"{IN}/p3_rows.csv.gz"); s = json.load(open(f"{IN}/p3_summary.json")); return df, s


def fig_p3(df):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    ms = ["hard", "bootstrap", "bayes", "ec", "oracle"]; col = {"hard": "#8c8c8c", "bootstrap": "#d98c1f", "bayes": "#1f4e79", "ec": "#2e8b57", "oracle": "k"}
    for ax, case in zip(axs, ["B_no_perception", "C_no_bridge", "D_no_interaction"]):
        types = sorted(df.type.unique())
        for j, ty in enumerate(types):
            x = df[(df.case == case) & (df.type == ty) & (df.rep == 0)]
            for k, m in enumerate(ms):
                r = x[x.method == m].iloc[0]; y = j + (k - 2) * .14
                ax.plot([r.lo, r.hi], [y, y], color=col[m], lw=2.5 if m != "oracle" else 1.2, label=m if j == 0 else None)
                ax.plot([r.lo], [y], "|", color=col[m]); ax.plot([r.hi], [y], "|", color=col[m])
            ax.plot(x.q.iloc[0], j, "r*", ms=7, label="true q*" if j == 0 else None)
        ax.set_yticks(range(len(types))); ax.set_yticklabels(types, fontsize=8); ax.set_title(case, fontsize=9); ax.axvline(.3, color="r", ls=":", lw=.8)
        ax.set_xlim(-.02, 1.02); ax.set_xlabel("risk (one replication; τ=.3 dotted)"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7, loc="lower right"); fig.suptitle("Fig 5. Supported vs unsupported queries: 95% intervals vs exact identification region (oracle)", fontsize=10)
    save(fig, "fig5_evidence_sufficiency")


def fig_arch():
    fig, ax = plt.subplots(figsize=(11, 5)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 5)
    def box(x, y, w, h, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.05", fc=c, ec="k", lw=.8)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    def arr(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1))
    box(.2, 3.8, 2.2, .8, "Perception bank\n(retrospective sensor pairs,\nsource-local)", "#dbe9f6")
    box(.2, 2.4, 2.2, .8, "Dynamics bank\n(ego-motion u, persistence)", "#dbe9f6")
    box(.2, 1.0, 2.2, .8, "Interaction bank\n(Phase-I outcomes, anchored;\nFROZEN in Phase II)", "#f6dbdb")
    box(3.0, 3.8, 2.4, .8, "Context-conditioned belief\nb_s(h) over local prototypes", "#e2f0d9")
    box(3.0, 2.4, 2.4, .8, "Weak bridge alignment\nlikelihood set C_B (δ)", "#fff2cc")
    box(3.0, 1.0, 2.4, .8, "Consequence decoder r(u,a)\n(frozen; unsupported → [0,1])", "#f6dbdb")
    box(6.0, 2.4, 2.4, .8, "Risk composition\nq_C = b_sᵀ C_s r(u,a)\nmin/max over C_B → [q_L, q_U]", "#ead1f5")
    box(8.9, 2.4, 1.9, .8, "Support-aware decision\nadmit q_U≤τ / reject q_L>τ\n/ abstain", "#d9d9d9")
    box(3.0, .05, 2.4, .6, "bridge pairs (local i, anchored j)", "#ffffff")
    arr(2.4, 4.2, 3.0, 4.2); arr(2.4, 2.8, 3.0, 4.0); arr(2.4, 1.4, 3.0, 1.4); arr(4.2, .65, 4.2, 2.4)
    arr(5.4, 4.2, 6.0, 3.0); arr(5.4, 2.8, 6.0, 2.8); arr(5.4, 1.4, 6.0, 2.6); arr(8.4, 2.8, 8.9, 2.8)
    ax.text(5.5, 4.85, "Fig 1. BCSI system (as implemented analytically in P1–P3; learned components only in P1-B)", ha="center", fontsize=10)
    save(fig, "fig1_architecture")


def p4():
    R = []
    for f in sorted(glob.glob(f"{IN}/p4/sig*/s*.json")):
        d = json.load(open(f))
        for r in d["rows"]: R.append(dict(r, sig=d["sig"], purity_A=d["purity"]["A"], purity_B=d["purity"]["B"], one_to_one=d["true_sigma"] is not None))
    x = pd.DataFrame(R)
    if len(x): x.to_csv(f"{OUT}/p4_long.csv", index=False)
    return x


def fig_p4(x):
    if not len(x): return
    sigs = sorted(x.sig.unique()); fig, ax = plt.subplots(2, len(sigs), figsize=(6 * len(sigs), 7.5), squeeze=False)
    col = {"hard_alignment": "#8c8c8c", "bcsi_bma": "#2e8b57", "contrastive_critic": "#b03a2e"}   # oracle composition MSE = 0 by construction
    for j, sg in enumerate(sigs):
        y = x[(x.sig == sg) & (x.bank == "A_full") & (x.variant == "normal") & (~x.drift)]
        for m, c in col.items():
            for act, ls in [("forward", "-"), ("creep", "--")]:
                z = y[(y.method == m) & (y.action == act)].groupby("nbr").mse; mu, se = z.mean(), z.std() / np.sqrt(z.count())
                NN = np.where(mu.index == 0, 10, mu.index); lo = np.minimum(1.96 * se, mu * .9)
                ax[0, j].errorbar(NN, mu, yerr=[lo, 1.96 * se], fmt="o" + ls, ms=3, color=c, label=f"{m} / {act}")
        ax[0, j].set_xscale("log"); ax[0, j].set_yscale("log"); ax[0, j].set_xlabel("bridges (0 at 10)"); ax[0, j].set_ylabel("MSE vs exact q*(h)")
        ax[0, j].set_title(f"P4 learned world, emission σ={sg} ({y.seed.nunique()} seeds)", fontsize=9); ax[0, j].grid(alpha=.3)
        z = x[(x.sig == sg) & (x.method.isin(["bcsi_interval", "bcsi_interval_gof_posthoc"])) & (x.nbr == 1000)]
        lab = z.bank + "/" + z.variant + np.where(z.drift, "/drift", "") + "/" + z.action
        g = z.assign(lab=lab).groupby(["lab", "method"])[["coverage", "false_safe", "resolved"]].mean().unstack("method")
        yy = np.arange(len(g)); w = .2
        for k, (met, c) in enumerate([("coverage", "#1f4e79"), ("false_safe", "#b03a2e"), ("resolved", "#2ca02c")]):
            ax[1, j].barh(yy + (k - 1) * w, g[(met, "bcsi_interval")], w, color=c, label=met + " (BCSI)")
            ax[1, j].plot(g[(met, "bcsi_interval_gof_posthoc")], yy + (k - 1) * w, "k|", ms=6, label="post-hoc GOF variant" if k == 0 else None)
        ax[1, j].set_yticks(yy); ax[1, j].set_yticklabels(g.index, fontsize=6.5); ax[1, j].set_title("BCSI interval at 1000 bridges", fontsize=9); ax[1, j].grid(alpha=.3)
    ax[0, 0].legend(fontsize=6); ax[1, 0].legend(fontsize=6, loc="lower right")
    fig.suptitle("Fig 6b. Minimal learned BCSI (P4): IIC prototypes + bridge alignment + frozen mixture decoder vs contrastive critic", fontsize=10); save(fig, "fig6b_p4_learned")


def main():
    os.makedirs(OUT, exist_ok=True); fig_arch()
    t, curves = p2_tables(); per, x = outcome_B(t); fig_p2(curves); fig_p2_robust(t)
    a, b = p1(); fig_p1(a, b); fig_p1_learned(b)
    df, s = p3(); fig_p3(df); x4 = p4(); fig_p4(x4)
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("## P1-A\n" + pd.DataFrame(a["results"]).T.to_markdown(floatfmt=".6f") + "\n\nrel. deviation from reference: " + json.dumps({k: round(v, 4) for k, v in a["rel_dev"].items()}) + "\n\n")
        f.write("## P2 80% crossings (inf = not reached by 10000)\n" + t.to_markdown(index=False, floatfmt=".4g") + "\n\n")
        f.write("## Outcome-B rule per meaningful regime (early = min(risk,decision) 80% crossing <= full-alignment crossing / 2; brake excluded; inf = censored at 10000)\n"
                + per.to_markdown() + f"\n\nfraction of regimes early (any action): {per.any_action_early.mean():.3f}; (all actions): {per.all_actions_early.mean():.3f}\n\n")
        p3t = df.groupby(["method", "case"])[["covers", "contains_oracle", "width", "oracle_width", "false_safe", "resolved", "correct"]].mean()
        f.write("## P3 by method x case\n" + p3t.to_markdown(floatfmt=".3f") + "\n\n")
        f.write("## P3 by type x method (case A)\n" + df[df.case == "A_all"].groupby(["type", "method"])[["covers", "width", "oracle_width", "false_safe", "resolved"]].mean().to_markdown(floatfmt=".3f") + "\n\n")
        f.write("## P3 AUROC (score = interval width)\n" + pd.DataFrame(s["auroc"]).T.to_markdown(floatfmt=".3f") + "\n\n")
        f.write("## P3 selective (false-safe among accepted; n accepted)\n" + pd.DataFrame({k: {m: f"{v['false_safe']:.4f} (n={v['n']})" for m, v in d.items()} for k, d in s["selective"].items()}).to_markdown() + "\n\n")
        f.write("## P3 width / oracle width (oracle > 0) and absolute width (oracle = 0)\n" + pd.DataFrame({"ratio": s["width_ratio_where_oracle_positive"], "abs_width_oracle0": s["abs_width_where_oracle_zero"]}).to_markdown(floatfmt=".3f") + "\n\n")
        if len(x4):
            y = x4[(x4.variant == "normal") & (~x4.drift)].groupby(["sig", "bank", "action", "nbr", "method"]).mse.mean().unstack("method")
            f.write("## P4 MSE (mean over seeds), normal bridges, no drift\n" + y.to_markdown(floatfmt=".4f") + "\n\n")
            y = x4[x4.method.str.startswith("bcsi_interval")].groupby(["sig", "bank", "variant", "drift", "action", "nbr", "method"])[
                ["coverage", "width", "false_safe", "resolved", "set_size", "true_alignment_in_set"]].mean()
            f.write("## P4 BCSI interval\n" + y.to_markdown(floatfmt=".3f") + "\n\n")
            f.write("## P4 prototype purity\n" + x4.groupby(["sig", "seed"])[["purity_A", "purity_B", "one_to_one"]].first().to_markdown(floatfmt=".3f") + "\n\n")
        if len(b):
            for split in ["test_heldout", "test_in", "test_heldout_drift"]:
                y = b[b.split == split].groupby(["method", "N"])[["mse", "false_safe", "ece"]].agg(["mean", "std"])
                f.write(f"## P1-B {split} (mean, sd over seeds)\n" + y.to_markdown(floatfmt=".5f") + "\n\n")
    print(open(f"{OUT}/tables.md").read()[:3000])


if __name__ == "__main__":
    main()
