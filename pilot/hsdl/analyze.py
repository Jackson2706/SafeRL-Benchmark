"""Aggregate metrics.json files -> per-seed CSV, mean±std tables, figures (only from actual results).
python -m pilot.hsdl.analyze exp/hsdl/e1 [exp/hsdl/e2 ...] --out exp/hsdl/report
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fixed entity -> colour (reference categorical palette order; never cycled)
COL = {"b1": "#257de0", "b2": "#f47230", "b3": "#00b894", "b2_dense": "#f2a600",
       "b4": "#ee7fac", "b4c": "#008a17", "hsdl": "#6a4ce2", "hsdl_b4": "#ec4647", "hsdl_rp": "#1b64be"}
NAME = {"b1": "B1 rec. FCSRL-MC", "b2": "B2 distill", "b3": "B3 balanced", "b2_dense": "B2-dense",
        "b4": "B4 hindsight", "b4c": "B4-centred", "hsdl": "HSDL", "hsdl_b4": "HSDL+B4", "hsdl_rp": "HSDL random-pair"}
KEYS = ["mse", "mse_haz", "mse_haz_true", "underest_true", "dec_cond_collision_true", "brier", "dist_err", "dist_err_differ", "haz_acc", "haz_acc_recov",
        "false_safe", "false_unsafe", "underest", "dec_collision", "dec_cond_collision",
        "dec_reward", "dec_stop_rate", "dec_unnecessary_stop"]
GROUP = ["mode", "W", "D", "p", "H", "ctx", "method"]


def load(dirs):
    rows, curves = [], []
    for d in dirs:
        for f in glob.glob(f"{d}/*/metrics.json"):
            r = json.load(open(f)); c = r["config"]
            base = dict(mode=c["mode"], W=c["W"], D=c["D"], p=c["p"], H=c["H"], ctx=c.get("ctx", "suffix"),
                        method=c["method"], lam=c["lam"], seed=c["seed"], train_time=c["train_time"],
                        deploy_params=c["deploy_params"], train_only_params=c["train_only_params"],
                        latency_ms=r["latency_ms_per_episode"], run=os.path.basename(os.path.dirname(f)))
            for probe in ("linear", "mlp", "head"):
                rows.append(dict(base, probe=probe, **{k: r[probe][k] for k in KEYS}))
                curves.append(dict(base, probe=probe, retention=r[probe]["retention"]))
    return pd.DataFrame(rows), pd.DataFrame(curves)


def table(df, probe):
    g = df[df.probe == probe].groupby(GROUP)
    agg = g[KEYS + ["train_time"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = g.size()
    return agg.reset_index()


def fmt(t, cols):
    out = t[GROUP[:-1] + ["method", "n_seeds"]].copy()
    for k in cols:
        out[k] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(t[f"{k}_mean"], t[f"{k}_std"].fillna(0))]
    return out


def _style(ax, title, xl, yl):
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel(xl); ax.set_ylabel(yl)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def line_vs(df, x, y, sel, fname, title, ylab, out, logy=False):
    d = df.query(sel)
    if d[x].nunique() < 2: return False
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, gm in d.groupby("method"):
        s = gm.groupby(x)[y].agg(["mean", "std"]).reset_index()
        ax.errorbar(s[x], s["mean"], yerr=s["std"].fillna(0), color=COL[m], lw=2, marker="o", ms=5,
                    capsize=3, label=NAME[m])
    if logy: ax.set_yscale("log")
    _style(ax, title, x, ylab); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/{fname}", dpi=150); plt.close(fig); return True


def scatter(df, xk, yk, sel, fname, title, xl, yl, out):
    d = df.query(sel)
    if d.empty: return
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for m, gm in d.groupby("method"):
        ax.scatter(gm[xk], gm[yk], color=COL[m], s=28, alpha=0.45, edgecolor="white", lw=0.5)
        ax.scatter(gm[xk].mean(), gm[yk].mean(), color=COL[m], s=90, edgecolor="white", lw=1.5, label=NAME[m])
        ax.annotate(NAME[m], (gm[xk].mean(), gm[yk].mean()), fontsize=7, xytext=(5, 4), textcoords="offset points")
    _style(ax, title, xl, yl); ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout(); fig.savefig(f"{out}/{fname}", dpi=150); plt.close(fig)


def retention_plot(cv, sel, fname, title, out):
    d = cv.query(sel)
    if d.empty: return
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m, gm in d.groupby("method"):
        a = np.array(gm["retention"].tolist()); t = np.arange(a.shape[1])
        mu, sd = a.mean(0), a.std(0)
        ax.plot(t, mu, color=COL[m], lw=2, label=NAME[m]); ax.fill_between(t, mu - sd, mu + sd, color=COL[m], alpha=0.12, lw=0)
    ax.axvline(2.5, color="#666666", lw=0.8, ls="--"); ax.text(2.7, ax.get_ylim()[1] * 0.92, "failure starts", fontsize=7, color="#666666")
    _style(ax, title, "time step t", "probe risk MSE (recoverable hazards)"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/{fname}", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", default="exp/hsdl/report")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df, cv = load(a.dirs)
    df.to_csv(f"{a.out}/per_seed_metrics.csv", index=False)
    with open(f"{a.out}/tables.md", "w") as f:
        for probe in ("linear", "mlp", "head"):
            t = table(df, probe); t.to_csv(f"{a.out}/agg_{probe}.csv", index=False)
            f.write(f"\n## Probe: {probe}\n\n" + fmt(t, ["mse_haz", "mse", "dist_err_differ", "haz_acc_recov",
                    "false_safe", "false_unsafe", "dec_cond_collision", "dec_reward"]).to_markdown(index=False) + "\n")
        eff = df[df.probe == "linear"].groupby("method")[["deploy_params", "train_only_params", "train_time", "latency_ms"]].mean()
        f.write("\n## Efficiency (mean over runs)\n\n" + eff.to_markdown() + "\n")
    L = "probe=='linear'"
    base = f"{L} and mode=='hidden_near' and ctx=='suffix'"
    line_vs(df, "D", "mse_haz", f"{base} and W==0 and p==0.2 and H==32", "fig1_risk_vs_D.png",
            "Frozen linear-probe risk MSE vs failure duration", "risk MSE (recoverable hazards)", a.out, logy=True)
    line_vs(df, "D", "dist_err_differ", f"{base} and W==0 and p==0.2 and H==32", "fig2_dist_vs_D.png",
            "Safety-distinction error vs failure duration", "distinction error (differing pairs)", a.out, logy=True)
    for W in sorted(df.W.unique()):
        sel = f"{base} and W=={W} and D==20 and p==0.2 and H==32"
        scatter(df, "false_unsafe", "false_safe", sel, f"fig3_fs_fu_W{W}.png",
                f"False-safe vs false-unsafe (τ=0.3, W={'full' if W == 0 else W})", "false-unsafe rate", "false-safe rate", a.out)
        scatter(df, "dec_reward", "dec_cond_collision", sel, f"fig4_coll_reward_W{W}.png",
                f"Decision rule: conditional collision vs reward (W={'full' if W == 0 else W})", "mean reward", "collision rate | recoverable hazard", a.out)
        retention_plot(cv, sel, f"retention_W{W}.png", f"Retention curve, hidden_near D=20 (W={'full' if W == 0 else W})", a.out)
    line_vs(df, "H", "mse_haz", f"{base} and W==0 and D==20 and p==0.2", "fig5_risk_vs_H.png",
            "Representation performance vs hidden-state dimension", "risk MSE (recoverable hazards)", a.out, logy=True)
    print(open(f"{a.out}/tables.md").read()[:6000])
