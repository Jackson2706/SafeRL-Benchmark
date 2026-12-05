"""Tables, rule checks and figures for Experiment H (only from saved results).
python -m pilot.hsdl.analyze_sct --out exp/hsdl/sct_report
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#84b9f3", "#666666", "#8c564b", "#17becf"]
G5 = ["in", "D1", "D2", "T1", "T2"]
OUT = "exp/hsdl/sct_report"
lines = []


def say(*x):
    s = " ".join(str(v) for v in x); print(s); lines.append(s)


def style(ax, title, xl="", yl=""):
    ax.set_title(title, fontsize=9, loc="left"); ax.set_xlabel(xl); ax.set_ylabel(yl)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(alpha=.25, lw=.6)


def md(df, f, title):
    with open(f"{OUT}/{f}", "a") as fh:
        fh.write(f"\n### {title}\n\n{df.to_markdown(floatfmt='.5f')}\n")


# ================================================================== H0 / H1 (single world)
H0M = ["T_fac", "T_plug", "T_dir", "T_lin", "T_cell", "S_fac", "S_fac_nodyn", "S_dir", "S_oracle", "S_feat", "S_sel", "S_sel_oracle",
       "M_fac", "M_oracle", "M_full"]


def h0():
    rows = []
    for f in sorted(glob.glob("exp/hsdl/sct_h0/*/metrics.json")):
        r = json.load(open(f)); hold = "".join(map(str, r["splits"]["hold"])); s = r["config"]["seed"]
        for m in H0M:
            if m in r:
                rows.append(dict(hold=hold, seed=s, model=m, K_in=r[m]["test"]["K"], K_held=r[m]["heldout"]["K"],
                                 bias_held=r[m]["heldout"]["bias"], fs01_held=r[m]["heldout"]["false_safe_01"]))
    if not rows: return None
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/H0_per_seed.csv", index=False)
    open(f"{OUT}/H0_tables.md", "w").write("# H0/H1 single-world reconfirmation (locked splits)\n")
    for h in sorted(df.hold.unique()):
        t = df[df.hold == h].pivot_table(index="model", values=["K_in", "K_held", "bias_held", "fs01_held"], aggfunc="mean").reindex(H0M).dropna(how="all")
        t["n_seeds"] = df[df.hold == h].groupby("model").seed.nunique()
        md(t, "H0_tables.md", f"hold-out cue ({h[0]},{h[1]}) {'[development]' if h == '10' else '[final]'} — mean over seeds")
    # rules
    say("## H0 rules")
    rec = []
    for h in sorted(df.hold.unique()):
        p = df[df.hold == h].pivot_table(index="seed", columns="model", values="K_held")
        if "S_fac" not in p or "T_fac" not in p: continue
        ratio = p.S_fac / p.T_fac; gap_survives = (ratio >= 1.5).sum() >= min(4, len(p))
        mfac = p.M_fac.mean() / p.T_fac.mean() if "M_fac" in p else np.nan
        say(f"hold {h}: S_fac/T_fac per seed {ratio.round(2).tolist()} -> gap survives(>=1.5x in >=4/5): {gap_survives}; "
            f"M_fac/T_fac (mean) {mfac:.2f} (input-selection expl. if <=1.25 and gap survives)")
        for m in ("S_feat", "S_sel", "S_sel_oracle", "M_fac", "M_full", "S_oracle", "M_oracle", "S_fac_nodyn", "T_plug", "T_dir"):
            if m not in p: continue
            base, teach = p.S_fac, p.T_fac; elig = (base - teach) >= .002
            R = (base - p[m]) / (base - teach)
            rec.append(dict(hold=h, model=m, R_mean=((base.mean() - p[m].mean()) / (base.mean() - teach.mean())),
                            R_min_eligible=R[elig].min() if elig.any() else np.nan, n_eligible=int(elig.sum()), n=len(p),
                            pass_70_50=bool(elig.all() and ((base.mean() - p[m].mean()) / (base.mean() - teach.mean())) >= .7 and (R >= .5).all())))
    tr = pd.DataFrame(rec); tr.to_csv(f"{OUT}/H1_transfer.csv", index=False); md(tr.set_index(["hold", "model"]), "H0_tables.md", "R_transfer (base S_fac, teacher T_fac, held-out cue)")
    # figures 1 (single-world part) and 3
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
    for ax, h in zip(axs, ["11", "00", "10"]):
        d = df[df.hold == h]
        if d.empty: continue
        ms = [m for m in H0M if m in d.model.unique()]
        for j, m in enumerate(ms):
            v = d[d.model == m].K_held.values; ax.bar(j, v.mean(), color=PAL[j % len(PAL)], alpha=.8)
            ax.scatter(np.full(len(v), j), v, s=9, color="k", zorder=3)
        ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=70, fontsize=7); ax.set_yscale("log")
        style(ax, f"hold-out cue ({h[0]},{h[1]}){' dev' if h == '10' else ''}: held-out K (dots = seeds)", "", "K (log)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1a_H0_teacher_vs_student.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, h in enumerate(["11", "00", "10"]):
        d = tr[tr.hold == h]
        ax.bar(np.arange(len(d)) + .27 * j, d.R_mean.clip(-1, 2), .27, label=f"hold {h}", color=PAL[j])
    ms = tr[tr.hold == "11"].model.tolist(); ax.set_xticks(np.arange(len(ms)) + .27); ax.set_xticklabels(ms, rotation=50, fontsize=7)
    ax.axhline(.7, ls="--", c="k", lw=.8); ax.axhline(0, c="k", lw=.6); ax.legend(fontsize=7)
    style(ax, "Teacher-to-student transfer recovery R (clipped to [-1,2]); dashed = .70 rule", "", "R_transfer")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_transfer_recovery_H0.png", dpi=130); plt.close(fig)
    return df


# ================================================================== multi-world
def key(c):
    return (c["stage"], c["iface"], c["ctx"], c["agg"], c["obj"], c["D"], c["ddim"], c.get("ft", ""))


def label(k):
    st, i, c, a, o, D, dd, ft = k
    return f"{i}/{c}/{a}" + ("" if o == "labels" else f"/{o}") + ("" if (D, dd) == (20, 8) else f"/D{D}dd{dd}") + (f"/ft{ft}" if ft else "")


def load_mw():
    runs = {}
    for f in sorted(glob.glob("exp/hsdl/sct_h[245]/*/metrics.json")):
        r = json.load(open(f)); c = r["config"]; runs.setdefault(key(c), {})[c["seed"]] = r
    return runs


def boot_diff(ra, rb, g, n=2000, seed=0, worlds=None):
    """World-clustered bootstrap (95%) of K_a - K_b on group g, within one seed (same test worlds)."""
    a, b = ra["per_world"][g], rb["per_world"][g]
    sa, sb, na = np.array(a["sse"]), np.array(b["sse"]), np.array(a["n"])
    if worlds is not None: sa, sb, na = sa[:worlds], sb[:worlds], na[:worlds]
    rng = np.random.default_rng(seed); W = len(sa); idx = rng.integers(0, W, (n, W))
    d = (sa[idx].sum(1) - sb[idx].sum(1)) / na[idx].sum(1)
    return float((sa.sum() - sb.sum()) / na.sum()), float(np.quantile(d, .025)), float(np.quantile(d, .975))


def mw(runs):
    rows = []
    for k, seeds in runs.items():
        for s, r in seeds.items():
            for src, res in (("model", r.get("test")), ("plugin", r.get("plugin_test")), ("plugin64", r.get("plugin64_test")),
                             ("prior_only", r.get("plugin_prior_only_test"))):
                if not res: continue
                for g in G5:
                    if g in res:
                        rows.append(dict(run=label(k), stage=k[0], seed=s, src=src, group=g, K=res[g]["K"], bias=res[g]["bias"],
                                         fs01=res[g]["false_safe_01"], ece=res[g]["ece"], params=r.get("params"),
                                         train_time=r.get("train_time"), latency=r.get("latency_ms_per_6144_queries"),
                                         mem=r.get("peak_mem_mb"), best_it=(r.get("train") or {}).get("best_it")))
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/MW_per_seed.csv", index=False)
    m = df[df.src == "model"]
    t = m.pivot_table(index="run", columns="group", values="K", aggfunc="mean").reindex(columns=G5)
    t["n_seeds"] = m.groupby("run").seed.nunique()
    t = t.join(m.groupby("run")[["params", "train_time", "latency", "mem", "best_it"]].mean())
    ref = (df[df.src.isin(["plugin", "prior_only"])].groupby(["src", "seed", "group"]).K.first().reset_index()   # identical test worlds in every run
           .pivot_table(index="src", columns="group", values="K").reindex(columns=G5))
    ref64 = df[df.src == "plugin64"].groupby(["seed", "group"]).K.first().reset_index().pivot_table(columns="group", values="K")
    open(f"{OUT}/MW_tables.md", "w").write("# Multi-world benchmark (H2-H4): K by group, mean over seeds\n")
    md(t.sort_values("T1"), "MW_tables.md", "Trained models (test worlds, bank 300 explore + 1000 strict/MCAR)")
    md(ref, "MW_tables.md", "References: explicit plug-in (full bank), prior-only plug-in"); md(ref64, "MW_tables.md", "plug-in from the same 64 rows (plugin64)")
    # std over seeds
    md(m.pivot_table(index="run", columns="group", values="K", aggfunc="std").reindex(columns=G5), "MW_tables.md", "K std over seeds")
    md(m.pivot_table(index="run", columns="group", values="bias", aggfunc="mean").reindex(columns=G5), "MW_tables.md", "bias (pred - q*)")
    md(m.pivot_table(index="run", columns="group", values="fs01", aggfunc="mean").reindex(columns=G5), "MW_tables.md", "false-safe rate at .1")
    return df


def get(runs, lab):
    for k, v in runs.items():
        if label(k) == lab: return v
    return {}


def rules(runs, df):
    say("\n## Multi-world decision rules (paired by seed; world-clustered 95% CI of the per-seed difference)")
    sct, none = get(runs, "controlled/stats/sct"), get(runs, "controlled/none/none")
    rec = []

    def paired(lab_a, A, lab_b, B, g, thr, kind):
        for s in sorted(set(A) & set(B)):
            ka, kb = A[s]["test"][g]["K"], B[s]["test"][g]["K"]
            d, lo, hi = boot_diff(A[s]["test"], B[s]["test"], g, seed=s)
            rec.append(dict(rule=kind, a=lab_a, b=lab_b, group=g, seed=s, K_a=ka, K_b=kb, ratio=ka / kb, thr=thr,
                            meets=ka <= thr * kb, diff=d, lo=lo, hi=hi, ci_excludes0=hi < 0))
    for g in ("T1", "T2", "in"):
        paired("controlled/stats/sct", sct, "controlled/none/none", none, g, .5, "H2 context vs context-free")
        for b in ("controlled/stats/concat", "controlled/stats/deepsets", "controlled/stats/qpool", "controlled/stats/feat"):
            paired("controlled/stats/sct", sct, b, get(runs, b), g, .8, "H3 sct vs info-matched")
            paired("controlled/stats/xattn", get(runs, "controlled/stats/xattn"), b, get(runs, b), g, .8, "H3 xattn vs info-matched")
        paired("learned/stats/sct", get(runs, "learned/stats/sct"), "controlled/stats/sct", sct, g, 1.5, "H4 learned vs controlled (query side)")
        paired("learned/fragl/sct", get(runs, "learned/fragl/sct"), "controlled/stats/sct", sct, g, 1.5, "H4 full learned extraction")
        paired("controlled/frag/sct", get(runs, "controlled/frag/sct"), "controlled/stats64/sct", get(runs, "controlled/stats64/sct"), g, 1.0, "fragments vs stats64 (same 64 rows)")
    # vs plug-in (stored in each run)
    for lab in ("controlled/stats/sct", "controlled/stats/xattn", "controlled/stats/deepsets", "controlled/stats/feat", "controlled/stats/concat",
                "controlled/stats/qpool", "learned/stats/sct", "learned/fragl/sct"):
        for s, r in get(runs, lab).items():
            for g in ("in", "T1", "T2"):
                d, lo, hi = boot_diff(r["test"], r["plugin_test"], g, seed=s)
                rec.append(dict(rule="vs plug-in", a=lab, b="plugin", group=g, seed=s, K_a=r["test"][g]["K"], K_b=r["plugin_test"][g]["K"],
                                ratio=r["test"][g]["K"] / r["plugin_test"][g]["K"], thr=1.0, meets=r["test"][g]["K"] <= r["plugin_test"][g]["K"],
                                diff=d, lo=lo, hi=hi, ci_excludes0=hi < 0))
    R = pd.DataFrame(rec); R.to_csv(f"{OUT}/MW_rules_per_seed.csv", index=False)
    if R.empty: return R
    S = R.groupby(["rule", "a", "b", "group"]).agg(K_a=("K_a", "mean"), K_b=("K_b", "mean"), ratio_mean=("ratio", "mean"),
                                                   seeds=("seed", "count"), meets_all=("meets", "all"), ci_all_below0=("ci_excludes0", "all")).reset_index()
    S["verdict"] = np.where(S.meets_all & S.ci_all_below0, "PASS", np.where(S.meets_all, "inconclusive", "fail"))
    md(S.set_index(["rule", "a", "b", "group"]), "MW_tables.md", "Rule checks (PASS needs threshold met AND CI<0 in every seed)")
    # H2 composition: sct vs its own removal ablation (I1 for T1, RB1 for T2), every seed
    rr = []
    for s, r in sct.items():
        c = r.get("conditions", {})
        if not c: continue
        for g, ab in (("T1", "I1_remove_shape2_prior"), ("T2", "RB1_no_fast_interaction")):
            rr.append(dict(seed=s, group=g, K_base=c["base"]["model"][g]["K"], K_ablated=c[ab]["model"][g]["K"],
                           plug_base=c["base"]["plugin"][g]["K"], plug_ablated=c[ab]["plugin"][g]["K"]))
    if rr:
        A = pd.DataFrame(rr); md(A.set_index(["group", "seed"]), "MW_tables.md", "H2: stats SCT vs the same frozen model with the supporting mechanism tokens removed")
    return R


def conditions(runs):
    rows = []
    for k, seeds in runs.items():
        for s, r in seeds.items():
            for cname, c in (r.get("conditions") or {}).items():
                for src in ("model", "plugin", "plugin64"):
                    if src in c:
                        for g in G5:
                            if g in c[src]:
                                rows.append(dict(run=label(k), seed=s, cond=cname, src=src, group=g, K=c[src][g]["K"], bias=c[src][g]["bias"],
                                                 pred_mean=(c.get("pred_mean") or {}).get(g) if src == "model" else None, truth_mean=c["truth_mean"][g],
                                                 spearman=c.get("spearman_dpred_vs_plugin"), max_abs=c.get("max_abs_dpred"), mean_abs=c.get("mean_abs_dpred")))
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/conditions_per_seed.csv", index=False)
    if df.empty: return df
    open(f"{OUT}/conditions_tables.md", "w").write("# Context interventions, Regime B, reliability stress (32 test worlds)\n")
    for g in ("T1", "T2", "in"):
        t = df[(df.group == g)].pivot_table(index=["run", "src"], columns="cond", values="K", aggfunc="mean")
        md(t, "conditions_tables.md", f"K on {g} by condition")
    sp = df[df.src == "model"].groupby(["run", "cond"])[["spearman", "max_abs", "mean_abs"]].mean().dropna(how="all")
    md(sp, "conditions_tables.md", "Agreement with the plug-in's expected change (Spearman), permutation / irrelevant-token sensitivity")
    return df


def h5(runs):
    rows = []
    for k, seeds in runs.items():
        for s, r in seeds.items():
            for arm, res in (r.get("H5") or {}).items():
                for src in ("model", "plugin", "plugin64"):
                    if src in res:
                        for g in ("in", "T1", "T2"):
                            pw = res[src]["per_world"][g]; sse, n = np.array(pw["sse"]), np.array(pw["n"])
                            rows.append(dict(run=label(k), seed=s, arm=arm.split("_")[0], n_new=int(arm.split("_n")[1]), src=src, group=g,
                                             K32=sse.sum() / n.sum(), K16=sse[:16].sum() / n[:16].sum()))
            for nk, lst in (r.get("H5_ft") or {}).items():
                for g in ("in", "T1", "T2"):
                    num = sum(w[g]["K"] * w[g]["n"] for w in lst); den = sum(w[g]["n"] for w in lst)
                    rows.append(dict(run=label(k), seed=s, arm="ft" + k[7], n_new=int(nk[1:]), src="model", group=g, K32=np.nan, K16=num / den))
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/H5_per_seed.csv", index=False)
    if df.empty: return df
    open(f"{OUT}/H5_tables.md", "w").write("# H5 knowledge accumulation (16 common test worlds: K16; frozen arms also on 32: K32)\n")
    for g in ("T1", "in", "T2"):
        t = df[df.group == g].pivot_table(index=["run", "arm", "src"], columns="n_new", values="K16", aggfunc="mean")
        md(t, "H5_tables.md", f"K16 on {g}")
    # rule: frozen D n=2000 >= 20% below A (n0), F n2000 and B n2000, every seed
    say("\n## H5 rule (frozen stats SCT, 16 common worlds)")
    for lab in ("controlled/stats/sct", "controlled/stats/xattn", "controlled/stats/deepsets", "controlled/stats/feat", "learned/stats/sct"):
        for g in ("T1", "in"):
            d = df[(df.run == lab) & (df.group == g) & (df.src == "model")]
            if d.empty: continue
            ok = []
            for s in sorted(d.seed.unique()):
                x = d[d.seed == s]
                kD = x[(x.arm == "D") & (x.n_new == 2000)].K16.values; kA = x[(x.arm == "D") & (x.n_new == 0)].K16.values
                kF = x[(x.arm == "F") & (x.n_new == 2000)].K16.values
                kB = df[(df.run == "controlled/stats/sct/ftB") & (df.seed == s) & (df.group == g) & (df.n_new == 2000)].K16.values
                if len(kD) and len(kA) and len(kF):
                    ok.append((s, kD[0], kA[0], kF[0], kB[0] if len(kB) else np.nan))
            if ok:
                passed = all(kd <= .8 * min(ka, kf, kb if not np.isnan(kb) else np.inf) for _, kd, ka, kf, kb in ok)
                say(f"{lab} {g}: (seed, D2000, A, F2000, B2000) {[(s, round(a, 5), round(b, 5), round(c, 5), round(e, 5)) for s, a, b, c, e in ok]} -> rule {passed}")
    return df


# ================================================================== figures
def figures(df, runs, cond, h5df):
    m = df[df.src == "model"]
    key_runs = ["controlled/none/none", "controlled/none/none_big", "controlled/stats/concat", "controlled/stats/deepsets", "controlled/stats/qpool",
                "controlled/stats/feat", "controlled/stats/xattn", "controlled/stats/sct", "controlled/stats64/sct", "controlled/frag/sct",
                "controlled/frag/xattn", "controlled/frag/deepsets"]
    plug = df[df.src == "plugin"].groupby(["seed", "group"]).K.first().groupby("group").mean()
    # fig1b / fig2: in vs held-out groups per model (dots = seeds)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, g in zip(axs, ("in", "T1", "T2")):
        ks = [r for r in key_runs if r in m.run.unique()]
        for j, r in enumerate(ks):
            v = m[(m.run == r) & (m.group == g)].K.values; ax.bar(j, v.mean(), color=PAL[j % len(PAL)], alpha=.8); ax.scatter(np.full(len(v), j), v, s=9, c="k", zorder=3)
        if g in plug: ax.axhline(plug[g], ls="--", c="k", lw=1, label="explicit plug-in")
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([k.replace("controlled/", "") for k in ks], rotation=70, fontsize=7); ax.set_yscale("log")
        style(ax, f"{g}: K (log), controlled interface; dashed = plug-in", "", "K"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1b_fig2_MW_in_vs_heldout.png", dpi=130); plt.close(fig)
    # fig3b: R_transfer (base context-free, teacher plug-in)
    rows = []
    for r in key_runs[2:]:
        for g in ("T1", "T2"):
            for s in m.seed.unique():
                kb = m[(m.run == "controlled/none/none") & (m.group == g) & (m.seed == s)].K.values; km = m[(m.run == r) & (m.group == g) & (m.seed == s)].K.values
                kt = df[(df.src == "plugin") & (df.group == g) & (df.seed == s)].K.values[:1]
                if len(kb) and len(km) and len(kt) and kb[0] - kt[0] >= .002:
                    rows.append(dict(run=r, group=g, seed=s, R=(kb[0] - km[0]) / (kb[0] - kt[0])))
    R = pd.DataFrame(rows)
    if not R.empty:
        R.to_csv(f"{OUT}/MW_transfer.csv", index=False)
        fig, ax = plt.subplots(figsize=(9, 4))
        for j, g in enumerate(("T1", "T2")):
            t = R[R.group == g].groupby("run").R.mean().reindex(key_runs[2:]).dropna()
            ax.bar(np.arange(len(t)) + .4 * j, t.values, .4, label=g, color=PAL[j])
        ax.set_xticks(np.arange(len(t)) + .2); ax.set_xticklabels([k.replace("controlled/", "") for k in t.index], rotation=50, fontsize=7)
        ax.axhline(.7, ls="--", c="k", lw=.8); ax.axhline(1, c="grey", lw=.6); ax.legend(fontsize=7)
        style(ax, "Multi-world: recovery of the plug-in's advantage over the context-free model (R_transfer)", "", "R")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig3b_transfer_recovery_MW.png", dpi=130); plt.close(fig)
    # fig4 composition matrix
    ks = [r for r in key_runs + ["learned/none/none", "ltf/none/none", "learned/stats/sct", "learned/stats/xattn", "learned/stats/deepsets",
                                 "pool/stats/sct", "learned/fragl/sct", "learned/fragl/xattn", "learned/fragl/deepsets"] if r in m.run.unique()]
    mat = m[m.run.isin(ks)].pivot_table(index="run", columns="group", values="K").reindex(ks).reindex(columns=G5)
    mat.loc["PLUG-IN (explicit)"] = plug.reindex(G5).values
    fig, ax = plt.subplots(figsize=(6.5, .32 * len(mat) + 1.5))
    im = ax.imshow(np.log10(mat.values), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(["in-support", "D1 dev cue", "D2 dev joint", "T1 test cue", "T2 test joint"], fontsize=7)
    ax.set_yticks(range(len(mat))); ax.set_yticklabels(mat.index, fontsize=7)
    for i in range(len(mat)):
        for j in range(5): ax.text(j, i, f"{mat.values[i, j]:.4f}", ha="center", va="center", fontsize=6, color="w")
    plt.colorbar(im, label="log10 K"); style(ax, "Compositional generalisation matrix (mean K over seeds)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_composition_matrix.png", dpi=130); plt.close(fig)
    # fig4b paired seeds: sct vs best info-matched on T1/T2
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, g in zip(axs, ("T1", "T2")):
        comps = ["controlled/stats/concat", "controlled/stats/deepsets", "controlled/stats/qpool", "controlled/stats/feat", "controlled/stats/xattn", "controlled/stats/sct"]
        for s in sorted(m.seed.unique()):
            ys = [m[(m.run == c) & (m.group == g) & (m.seed == s)].K.mean() for c in comps]
            ax.plot(range(len(comps)), ys, "-o", ms=4, label=f"seed {s}")
        if g in plug: ax.axhline(plug[g], ls="--", c="k", lw=1)
        ax.set_xticks(range(len(comps))); ax.set_xticklabels([c.split("/")[-1] for c in comps], fontsize=7); ax.set_yscale("log"); ax.legend(fontsize=7)
        style(ax, f"{g}: paired seeds, identical stats tokens (dashed = plug-in)", "", "K")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4b_paired_attention_vs_simple.png", dpi=130); plt.close(fig)
    # fig5/6 H5
    if not h5df.empty:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, g in zip(axs, ("T1", "in")):
            d = h5df[h5df.group == g]
            for j, (r, arm, src) in enumerate([("controlled/stats/sct", "D", "model"), ("controlled/stats/sct", "F", "model"), ("controlled/stats/sct", "D", "plugin"),
                                                ("controlled/stats/deepsets", "D", "model"), ("controlled/stats/feat", "D", "model"),
                                                ("learned/stats/sct", "D", "model")]):
                x = d[(d.run == r) & (d.arm == arm) & (d.src == src)]
                if x.empty: continue
                mm = x.groupby("n_new").K16.mean(); ax.plot(mm.index, mm.values, "-o", ms=4, color=PAL[j], label=f"{r.split('/')[0][:4]}/{r.split('/')[-1]} {arm} {src}")
                if arm == "F": mm0 = d[(d.run == r) & (d.arm == "D") & (d.src == src) & (d.n_new == 0)].K16.mean(); ax.plot([0], [mm0], "o", color=PAL[j])
            ax.set_xscale("symlog", linthresh=100); ax.legend(fontsize=6)
            style(ax, f"{g}: frozen parameters, bank updated with n collision-free episodes (D own world, F other world)", "n Phase-II episodes", "K (16 worlds)")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig5_phase2_knowledge_frozen.png", dpi=130); plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, g in zip(axs, ("T1", "in")):
            d = h5df[h5df.group == g]
            arms = [("controlled/stats/sct", "D", "model", "D frozen model, bank updated"), ("controlled/stats/sct", "F", "model", "F frozen, irrelevant bank"),
                    ("controlled/stats/sct", "D", "plugin", "G plug-in, bank updated"), ("controlled/stats/sct/ftB", "ftB", "model", "B params on Phase-I replay"),
                    ("controlled/none/none/ftC", "ftC", "model", "C context-free, params updated"), ("controlled/stats/sct/ftE", "ftE", "model", "E params + bank updated")]
            for j, (r, arm, src, lab_) in enumerate(arms):
                x = d[(d.run == r) & (d.arm == arm) & (d.src == src)]
                if x.empty: continue
                for s in x.seed.unique():
                    xs = x[x.seed == s].sort_values("n_new"); ax.plot(xs.n_new, xs.K16, "-", color=PAL[j], alpha=.35, lw=.8)
                mm = x.groupby("n_new").K16.mean(); ax.plot(mm.index, mm.values, "-o", ms=4, color=PAL[j], label=lab_)
            ax.set_xscale("symlog", linthresh=100); ax.set_yscale("log"); ax.legend(fontsize=6)
            style(ax, f"{g}: frozen-parameter context updates vs parameter learning (thin = seeds)", "n Phase-II episodes", "K (16 worlds)")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig6_frozen_vs_parameter_learning.png", dpi=130); plt.close(fig)
    # fig7 interventions
    if not cond.empty:
        cs = ["base", "I1_remove_shape2_prior", "I2_add_prior22", "I3a_irrelevant_tokens", "I3b_swap_world_bank", "I4_wrong_r_fast_go", "RB1_no_fast_interaction", "RB2_joint_violation", "I6_bank_50_0", "I6_bank_600_2000"]
        fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
        for ax, g in zip(axs, ("T1", "T2")):
            rs = ["controlled/stats/sct", "controlled/stats/xattn", "controlled/stats/deepsets", "controlled/stats/concat", "controlled/stats/feat", "learned/stats/sct"]
            for j, r in enumerate(rs):
                x = cond[(cond.run == r) & (cond.src == "model") & (cond.group == g)].groupby("cond").K.mean().reindex(cs)
                ax.plot(range(len(cs)), x.values, "-o", ms=4, color=PAL[j], label=r.replace("controlled/", ""))
            x = cond[(cond.run == "controlled/stats/plugin") & (cond.src == "plugin") & (cond.group == g)].groupby("cond").K.mean().reindex(cs)
            ax.plot(range(len(cs)), x.values, "--k", lw=1.2, label="plug-in (expected)")
            ax.set_xticks(range(len(cs))); ax.set_xticklabels(cs, rotation=60, fontsize=7); ax.set_yscale("log"); ax.legend(fontsize=6)
            style(ax, f"{g}: K under context interventions", "", "K")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig7_context_interventions.png", dpi=130); plt.close(fig)
        # fig10 reliability
        ss = ["S_complete_masked", "S_mcar_masked", "S_mar_masked", "S_mar_em", "S_severe_masked", "S_severe_em"]
        fig, ax = plt.subplots(figsize=(8, 4))
        for j, r in enumerate(["controlled/stats/sct", "controlled/stats/deepsets", "controlled/stats/feat", "controlled/frag/sct", "learned/stats/sct"]):
            x = cond[(cond.run == r) & (cond.src == "model") & (cond.group == "T1")].groupby("cond").K.mean().reindex(ss)
            ax.plot(range(len(ss)), x.values, "-o", color=PAL[j], label=r.replace("controlled/", ""))
        x = cond[(cond.run == "controlled/stats/plugin") & (cond.src == "plugin") & (cond.group == "T1")].groupby("cond").K.mean().reindex(ss)
        ax.plot(range(len(ss)), x.values, "--k", label="plug-in")
        ax.set_xticks(range(len(ss))); ax.set_xticklabels(ss, rotation=30, fontsize=7); ax.set_yscale("log"); ax.legend(fontsize=7)
        style(ax, "T1: Phase-II verification mechanism (masked tokens vs EM-corrected prior tokens)", "", "K")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig10_reliability.png", dpi=130); plt.close(fig)
    # fig8 controlled vs learned
    pairs = [("controlled/none/none", "learned/none/none"), ("controlled/stats/sct", "learned/stats/sct"), ("controlled/stats/xattn", "learned/stats/xattn"),
             ("controlled/stats/deepsets", "learned/stats/deepsets"), ("controlled/frag/sct", "learned/fragl/sct"), ("controlled/frag/xattn", "learned/fragl/xattn"),
             ("controlled/frag/deepsets", "learned/fragl/deepsets"), ("controlled/stats/sct", "pool/stats/sct"), ("controlled/none/none", "ltf/none/none")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3))
    for ax, g in zip(axs, ("T1", "in")):
        for j, (c, l) in enumerate(pairs):
            for s in m.seed.unique():
                a_ = m[(m.run == c) & (m.group == g) & (m.seed == s)].K.values; b_ = m[(m.run == l) & (m.group == g) & (m.seed == s)].K.values
                if len(a_) and len(b_): ax.plot([j - .15, j + .15], [a_[0], b_[0]], "-o", ms=3, color=PAL[j % len(PAL)])
        ax.set_xticks(range(len(pairs))); ax.set_xticklabels([f"{c.split('/', 1)[1]}\n→ {l.split('/')[0]}/{l.split('/', 1)[1]}" for c, l in pairs], fontsize=5, rotation=45)
        ax.set_yscale("log"); style(ax, f"{g}: controlled (left) vs learned interface (right), paired seeds", "", "K")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig8_controlled_vs_learned.png", dpi=130); plt.close(fig)
    # fig9 distractors / length
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, base in enumerate(["learned/stats/sct", "learned/none/none"]):
        xs, ys = [], []
        for suf, lab in (("", "D20 dd8"), ("/D100dd8", "D100 dd8"), ("/D20dd32", "D20 dd32")):
            v = m[(m.run == base + suf) & (m.group == "T1")].K
            if len(v): xs.append(lab); ys.append(v.mean()); ax.scatter([lab] * len(v), v, s=10, color=PAL[j])
        ax.plot(xs, ys, "-", color=PAL[j], label=base)
    ax.set_yscale("log"); ax.legend(fontsize=7); style(ax, "T1: learned interface vs delay length and distractor dimension", "", "K")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig9_distractors.png", dpi=130); plt.close(fig)
    # fig11 compute
    c = m.groupby("run")[["params", "latency", "train_time"]].mean().dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(c.params, c.latency, s=18)
    for r, row in c.iterrows(): ax.annotate(r, (row.params, row.latency), fontsize=5)
    ax.set_xscale("log"); style(ax, "Parameters vs inference latency (6144 queries, 16 worlds; plug-in has 0 trainable params)", "trainable parameters", "ms")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig11_compute.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=OUT); a = ap.parse_args(); OUT = a.out; os.makedirs(OUT, exist_ok=True)
    h0()
    runs = load_mw()
    if runs:
        df = mw(runs); rules(runs, df); cond = conditions(runs); h5df = h5(runs); figures(df, runs, cond, h5df)
    open(f"{OUT}/analysis_stdout.txt", "w").write("\n".join(lines) + "\n")
