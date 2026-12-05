"""Tables + figures for Sense-of-Danger experiments E, F, G (only from saved results).
python -m pilot.hsdl.analyze_sod [e|f|g|all] --out exp/hsdl/sod_report
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#84b9f3", "#666666"]
NS = [0, 100, 500, 1000, 2000]
KEYS = ["K", "K_go", "K_creep", "K_recov", "K_free", "K_irred", "brier", "false_safe", "false_unsafe", "false_safe_01",
        "false_unsafe_01", "underest", "bias", "ece", "collision", "cond_collision", "coverage", "reward"]


def _style(ax, title, xl, yl):
    ax.set_title(title, fontsize=9, loc="left"); ax.set_xlabel(xl); ax.set_ylabel(yl)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(alpha=.25, lw=.6)


def agg(df, by, cols):
    g = df.groupby(by)[cols]
    return g.mean().round(5).astype(str) + " ± " + g.std().round(5).astype(str)


# ---------------------------------------------------------------- E
def e(out):
    rows = []
    for f in glob.glob("exp/hsdl/sod_e/*/metrics.json"):
        r = json.load(open(f)); c = r["config"]
        row = dict(target=c["target"] + ("+es" if c.get("es") else ""), D=c["D"], H=c["H"], seed=c["seed"], target_mse=r["target_mse_vs_qstar"],
                   probe_linear=r["probe_linear"]["K"], probe_mlp=r["probe_mlp"]["K"],
                   probe_conv=max(r["probe_linear"]["rel_change_last"], r["probe_mlp"]["rel_change_last"]),
                   heldout_K=r["heldout"]["K"], teacher_K=r.get("teacher", {}).get("test", {}).get("K"),
                   **{k: r["test"][k] for k in KEYS}, **{f"acct_{k}": v for k, v in r["accounting"].items() if k != "note"})
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(f"{out}/E_per_seed.csv", index=False)
    order = ["oracle", "mc16", "mc4", "mc1", "td", "teacher", "teacher_suff", "logged", "mc16+es", "mc1+es", "logged+es"]
    cols = ["K", "probe_linear", "probe_mlp", "K_recov", "K_irred", "false_safe_01", "bias", "teacher_K", "target_mse", "heldout_K"]
    with open(f"{out}/E_tables.md", "w") as fh:
        for (D, H), g in df.groupby(["D", "H"]):
            t = agg(g, "target", cols).reindex([o for o in order if o in set(g.target)])
            fh.write(f"### E: D={D}, H={H} (mean ± sd over seeds, n={g.groupby('target').size().min()}-{g.groupby('target').size().max()})\n\n{t.to_markdown()}\n\n")
        acc = df.groupby("target")[[c for c in df.columns if c.startswith("acct_")]].mean().reindex(order)
        fh.write("### E: supervision accounting (per run)\n\n" + acc.to_markdown() + "\n")
    # fig 5: frozen-representation error vs observation-failure duration (D), H=8
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, col, title in zip(axs, ["K", "probe_mlp"], ["own head", "frozen MLP probe (decision step)"]):
        for i, t in enumerate(order):
            g = df[(df.target == t) & (df.H == 8)]
            if g.empty: continue
            mu = g.groupby("D")[col].mean(); ax.plot(mu.index, mu.values, marker="o", color=PAL[i % len(PAL)], label=t, lw=1.8)
            ax.scatter(g.D, g[col], color=PAL[i % len(PAL)], s=10, alpha=.5)
        ax.axhline(.039, ls="--", color="#666666", lw=.8); ax.axhline(.0124, ls=":", color="#666666", lw=.8)
        ax.set_yscale("log"); _style(ax, f"E: avoided-action risk MSE, {title} (H=8)", "silent-failure duration D", "risk MSE vs q*")
    axs[0].legend(fontsize=7, frameon=False, ncol=2); fig.text(.01, .01, "dashed: constant predictor; dotted: exact cue prior", fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}/fig5_E_frozen_error_vs_D.png", dpi=140); plt.close(fig)
    print(open(f"{out}/E_tables.md").read())
    return df


# ---------------------------------------------------------------- F
def f_load():
    rows, rel = [], []
    for f in glob.glob("exp/hsdl/sod_f/*/metrics.json"):
        r = json.load(open(f)); c = r["config"]
        base = dict(method=c["method"], phase2=c["phase2"], tin=c.get("tin", "full"), verify=c["verify"], belief=c["belief"], seed=c["seed"])
        for st in ["phase1"] + [f"n{n}" for n in NS]:
            if st not in r: continue
            x = r[st]; a = x.get("accounting", {})
            rows.append(dict(base, stage=st, n=-1 if st == "phase1" else int(st[1:]), heldout_K=x["heldout"]["K"],
                             teacher_K=x.get("teacher", {}).get("test", {}).get("K"),
                             teacher_belief=x.get("teacher", {}).get("test", {}).get("belief_mse"),
                             teacher_heldout_K=x.get("teacher", {}).get("heldout", {}).get("K"),
                             violations=a.get("violations_observed"), phase2_violations=a.get("phase2_violations"),
                             verifications=a.get("verifications"), outcome_samples=a.get("outcome_samples"),
                             **{k: x["test"][k] for k in KEYS}))
    return pd.DataFrame(rows)


def f(out):
    df = f_load(); df.to_csv(f"{out}/F_per_seed.csv", index=False)
    if df.empty: return df
    lab = {"f2": "F2 outcome", "f3": "F3 obs+ver", "f3_obs": "F3-obs SSL", "f4": "F4 belief aux", "f5": "F5 direct",
           "f5s": "F5s soft-label", "f6_freeze": "F6 fact. frozen r", "f6_update": "F6 fact. updated r", "oracle": "F-oracle"}
    order = list(lab)
    with open(f"{out}/F_tables.md", "w") as fh:
        for (p2, tin), g in df.groupby(["phase2", "tin"]):
            piv = g.pivot_table(index="method", columns="n", values="K", aggfunc="mean").reindex([o for o in order if o in set(g.method)])
            piv.columns = ["F0 (Phase I)" if c == -1 else ("F1 replay (n=0)" if c == 0 else f"n={c}") for c in piv.columns]
            fh.write(f"### F: student avoided-action K, Phase II = {p2}, teacher inputs = {tin} (mean over seeds)\n\n{piv.round(5).to_markdown()}\n\n")
            tp = g.dropna(subset=["teacher_K"]).pivot_table(index="method", columns="n", values="teacher_K", aggfunc="mean")
            if not tp.empty:
                fh.write(f"Teacher-level K ({p2}, {tin}):\n\n{tp.round(5).to_markdown()}\n\n")
            # pre-registered accumulation rule at n=2000: >=20% below both F0 and F1, every seed
            dec = []
            for m, gm in g.groupby("method"):
                w = gm.pivot_table(index="seed", columns="n", values="K")
                if not {-1, 0, 2000} <= set(w.columns): continue
                ref = np.minimum(w[-1], w[0]); red = 1 - w[2000] / ref
                gm2 = gm[gm.n == 2000].set_index("seed"); g0 = gm[gm.n == -1].set_index("seed")
                mean_red = 1 - w[2000].mean() / min(w[-1].mean(), w[0].mean())
                dec.append(dict(method=m, K_F0=w[-1].mean(), K_F1=w[0].mean(), K_2000=w[2000].mean(),
                                rel_reduction_vs_min_F0_F1=red.mean(), min_seed_reduction=red.min(),
                                # SOD_PROTOCOL §6 as registered: >=20% below both MEANS and better in every seed (C12)
                                registered_rule=bool(mean_red >= .2 and (red > 0).all()),
                                strict_every_seed_20=bool((red >= .2).all()),
                                useful_below_cue_prior=bool(w[2000].mean() < .0124),
                                d_false_unsafe=(gm2.false_unsafe - g0.false_unsafe).mean(), d_ece=(gm2.ece - g0.ece).mean(),
                                phase2_violations=gm2.phase2_violations.mean()))
            if dec:
                fh.write(f"Pre-registered accumulation test ({p2}, {tin}):\n\n{pd.DataFrame(dec).round(4).to_markdown(index=False)}\n\n")
    # figs 1,3,4: K vs new episodes with Phase I point and transition marker; fig 2 vs cumulative violations
    for (p2, tin), g in df.groupby(["phase2", "tin"]):
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        for i, m in enumerate([o for o in order if o in set(g.method)]):
            gm = g[g.method == m]; xs = gm.n.replace(-1, -150)
            mu = gm.groupby("n")[["K", "K_go", "violations"]].mean(); xm = mu.index.to_series().replace(-1, -150)
            for ax, col in zip(axs[:2], ["K", "K_go"]):
                ax.plot(xm, mu[col], marker="o", color=PAL[i % len(PAL)], label=lab[m], lw=1.6); ax.scatter(xs, gm[col], color=PAL[i % len(PAL)], s=8, alpha=.4)
            axs[2].plot(mu.violations, mu.K, marker="o", color=PAL[i % len(PAL)], lw=1.6)
        for ax in axs[:2]:
            ax.axvline(-75, color="#191919", lw=.8, ls="--"); ax.text(-140, ax.get_ylim()[1] * .9 if ax.get_yscale() == "linear" else 0, "Phase I | II", fontsize=7)
        _style(axs[0], f"F ({p2}, {tin} teacher inputs): K vs new Phase II episodes", "new Phase II episodes (−150 = end of Phase I; 0 = replay-only)", "risk MSE vs q*")
        _style(axs[1], f"F ({p2}, {tin}): error for 'go'" + (" (never executed in Phase II)" if p2 != "lowexp" else ""), "new Phase II episodes", "risk MSE (go)")
        _style(axs[2], f"F ({p2}, {tin}): K vs cumulative observed violations", "cumulative realised violations (Phase I + II)", "risk MSE vs q*")
        for ax in axs: ax.set_yscale("log")
        axs[0].legend(fontsize=7, frameon=False, ncol=2); fig.tight_layout(); fig.savefig(f"{out}/fig1-4_F_{p2}_{tin}.png", dpi=140); plt.close(fig)
    # fig 8: collision vs coverage/reward at n=2000; fig 9: held-out; fig 10: frozen/replay/outcome/evidence comparison
    last = df[(df.n == 2000) & (df.tin == "full")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, ((p2, m), g) in enumerate(last.groupby(["phase2", "method"])):
        mk = {"strict": "o", "cautious": "s", "lowexp": "^"}[p2]
        axs[0].scatter(g.coverage.mean(), g.collision.mean(), marker=mk, color=PAL[order.index(m)], s=40)
        axs[1].scatter(g.reward.mean(), g.collision.mean(), marker=mk, color=PAL[order.index(m)], s=40, label=f"{lab[m]} ({p2})")
    _style(axs[0], "F (n=2000): collision vs coverage (decision rule: cheapest action with risk ≤ .1)", "coverage (fraction not bypassing)", "expected collision rate")
    _style(axs[1], "F (n=2000): collision vs task reward", "expected reward", "expected collision rate")
    axs[1].legend(fontsize=6, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(1, 1)); fig.tight_layout()
    fig.savefig(f"{out}/fig8_F_collision_reward.png", dpi=140); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, col, ttl in zip(axs, ["K", "heldout_K"], ["training cue combinations", "held-out cue combination (1,1)"]):
        sub = df[(df.tin == "full") & (df.phase2 == "cautious")]
        ms = [o for o in order if o in set(sub.method)]
        for j, (lbl, cond) in enumerate([("F0 Phase I", sub.n == -1), ("F1 replay", sub.n == 0), ("n=2000", sub.n == 2000)]):
            g = sub[cond].groupby("method")[col]; mu, sd = g.mean().reindex(ms), g.std().reindex(ms)
            ax.bar(np.arange(len(ms)) + (j - 1) * .27, mu, .26, yerr=sd, color=PAL[j], label=lbl, capsize=2)
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([lab[m] for m in ms], rotation=35, ha="right", fontsize=7); ax.set_yscale("log")
        _style(ax, f"F (cautious): student K, {ttl}", "", "risk MSE vs q*")
    axs[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(f"{out}/fig9-10_F_comparison_heldout.png", dpi=140); plt.close(fig)
    print(open(f"{out}/F_tables.md").read())
    return df


# ---------------------------------------------------------------- G
def g(out):
    rows, rel, bnd = [], [], []
    for fn in glob.glob("exp/hsdl/sod_g/*.json"):
        r = json.load(open(fn)); c = r["config"]
        for m, v in r.items():
            if isinstance(v, dict) and "test" in v and isinstance(v["test"], dict) and "K" in v["test"]:
                rows.append(dict(cond=c["cond"], seed=c["seed"], method=m, heldout_K=v["heldout"]["K"], e_hat=v.get("e_hat"),
                                 belief_mse=v["test"].get("belief_mse"), **{k: v["test"][k] for k in KEYS}))
                rel.append(dict(cond=c["cond"], seed=c["seed"], method=m, rel=v["test"]["reliability"]))
        for split, b in r["g6_bounds"].items():
            bnd.append(dict(cond=c["cond"], seed=c["seed"], split=split, **b))
        rows.append(dict(cond=c["cond"], seed=c["seed"], method="_meta", K=np.nan, verified_rate=r["verified_rate"],
                         verified_hazard_rate=r["verified_hazard_rate"], true_hazard_rate=r["true_hazard_rate"]))
    df = pd.DataFrame(rows); df.to_csv(f"{out}/G_per_seed.csv", index=False); bd = pd.DataFrame(bnd); bd.to_csv(f"{out}/G_bounds.csv", index=False)
    if df.empty: return df
    conds = [c for c in ["complete", "mcar", "mild", "severe", "nocov", "mar", "policy"] if c in set(df.cond)]
    d = df[df.method != "_meta"]
    with open(f"{out}/G_tables.md", "w") as fh:
        meta = df[df.method == "_meta"].groupby("cond")[["verified_rate", "verified_hazard_rate", "true_hazard_rate"]].mean().reindex(conds)
        fh.write("### G: Phase II verification statistics\n\n" + meta.round(3).to_markdown() + "\n\n")
        for col in ["K", "bias", "false_safe_01", "false_unsafe_01", "ece", "heldout_K"]:
            piv = d.pivot_table(index="method", columns="cond", values=col, aggfunc="mean")[conds]
            fh.write(f"### G: teacher-level {col} (mean over {d.seed.nunique()} seeds)\n\n{piv.round(5).to_markdown()}\n\n")
        sd = d.pivot_table(index="method", columns="cond", values="K", aggfunc="std")[conds]
        fh.write(f"### G: K standard deviation over seeds\n\n{sd.round(5).to_markdown()}\n\n")
        eh = d[d.method.str.startswith("g5_em")].dropna(subset=["e_hat"])
        if not eh.empty:
            eh = eh.assign(e0_hat=eh.e_hat.str[0], e1_hat=eh.e_hat.str[1]).groupby(["method", "cond"])[["e0_hat", "e1_hat"]].mean()
            fh.write("### G5: estimated verification propensities [e(X=0), e(X=1)]\n\n" + eh.round(3).to_markdown() + "\n\n")
        fh.write("### G6: partial-identification bounds (Phase II only, simultaneous per cell)\n\n" +
                 bd.groupby(["split", "cond"])[["coverage_of_true_b", "width", "width_go_risk", "conservative_go_rate", "conservative_collision"]].mean().round(4).to_markdown() + "\n")
    # fig 6: false-safe / false-unsafe vs selectivity; fig 7: calibration unbiased vs selective
    sel = [c for c in ["complete", "mcar", "mild", "severe", "nocov"] if c in conds]
    meths = [m for m in ["g2_masked_suff", "g1_neg_suff", "g3_hist_ipw_suff", "g4_oracle_ipw_suff", "g5_em_suff", "g0_outcome_suff"] if m in set(d.method)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for i, m in enumerate(meths):
        for ax, col in zip(axs, ["K", "false_safe_01", "false_unsafe_01"]):
            gm = d[d.method == m]; mu = gm.groupby("cond")[col].mean().reindex(sel)
            ax.plot(range(len(sel)), mu.values, marker="o", color=PAL[i % len(PAL)], label=m.replace("_suff", ""), lw=1.6)
            for j, cnd in enumerate(sel):
                ax.scatter([j] * len(gm[gm.cond == cnd]), gm[gm.cond == cnd][col], color=PAL[i % len(PAL)], s=8, alpha=.4)
    for ax, col in zip(axs, ["avoided-action risk MSE (log)", "false-safe rate at τ=.1", "false-unsafe rate at τ=.1"]):
        ax.set_xticks(range(len(sel))); ax.set_xticklabels(sel); _style(ax, f"G (cue+evidence teachers): {col.split(' (')[0]}", "verification condition", col)
    axs[0].set_yscale("log"); axs[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(f"{out}/fig6_G_selectivity.png", dpi=140); plt.close(fig)
    rl = pd.DataFrame(rel); fig, ax = plt.subplots(figsize=(5, 4.4))
    for i, (cnd, m) in enumerate([("mcar", "g2_masked_suff"), ("severe", "g2_masked_suff"), ("severe", "g5_em_suff"), ("severe", "g4_oracle_ipw_suff")]):
        g_ = rl[(rl.cond == cnd) & (rl.method == m)]
        if g_.empty: continue
        pts = np.array([p for rr in g_.rel for p in rr])
        ax.scatter(pts[:, 0], pts[:, 1], s=np.clip(pts[:, 2] / 40, 4, 60), color=PAL[i % len(PAL)], alpha=.6, label=f"{m.replace('_suff', '')} | {cnd}")
    ax.plot([0, 1], [0, 1], color="#191919", lw=.8); _style(ax, "G: reliability (predicted vs exact risk, go/creep)", "mean predicted risk (bin)", "mean exact risk q* (bin)")
    ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(f"{out}/fig7_G_calibration.png", dpi=140); plt.close(fig)
    print(open(f"{out}/G_tables.md").read())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("which", default="all", nargs="?"); ap.add_argument("--out", default="exp/hsdl/sod_report")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for k, fn in {"e": e, "f": f, "g": g}.items():
        if a.which in (k, "all"): fn(a.out)
