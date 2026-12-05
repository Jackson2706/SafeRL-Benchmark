"""Tables + plots for diagnostics A, B, C, D (only from saved results).
python -m pilot.hsdl.analyze_diag a|b|c|d --out exp/hsdl/diag_report
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RCOL = {"orig_head": "#191919", "reinit_head": "#257de0", "linear": "#f47230", "mlp16": "#00b894", "mlp64": "#f2a600",
        "mlp256": "#ee7fac", "mlp256x2": "#008a17", "linear_T": "#6a4ce2", "mlp256x2_T": "#ec4647",
        "linear_T_hc": "#84b9f3", "mlp256x2_T_hc": "#1757ac", "linear_per_t": "#9c9c9c"}
MNAME = {"b2": "B2 terminal", "b2_dense": "B2-dense", "b4": "B4 hindsight"}


def _style(ax, title, xl, yl):
    ax.set_title(title, fontsize=9, loc="left"); ax.set_xlabel(xl); ax.set_ylabel(yl)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def diag_a(out):
    rows, curves = [], []
    for f in glob.glob("exp/hsdl/diag_a/*.json"):
        r = json.load(open(f)); c = r["config"]
        for k, v in r["readouts"].items():
            rows.append(dict(method=c["method"], W=c["W"], seed=c["seed"], readout=k, mse_haz=v["mse_haz"],
                             train_mse_haz=v["train_mse_haz"], excess_bce_haz=v.get("excess_bce_haz"),
                             false_safe=v["false_safe"], false_unsafe=v["false_unsafe"],
                             converged=v["converged"], rel_change_last=v["rel_change_last"], n_params=v["n_params"]))
            curves.append(dict(method=c["method"], W=c["W"], seed=c["seed"], readout=k, ret=v["retention"]))
    df = pd.DataFrame(rows); df.to_csv(f"{out}/diagA_per_seed.csv", index=False)
    g = df.groupby(["W", "method", "readout"]).agg(mse_haz=("mse_haz", "mean"), mse_haz_sd=("mse_haz", "std"),
                                                    train_mse_haz=("train_mse_haz", "mean"), excess_bce=("excess_bce_haz", "mean"),
                                                    false_safe=("false_safe", "mean"), converged=("converged", "mean"),
                                                    n=("seed", "count")).reset_index()
    g.to_csv(f"{out}/diagA_agg.csv", index=False)
    piv = g.pivot_table(index=["W", "readout"], columns="method", values="mse_haz").round(5)
    with open(f"{out}/diagA_tables.md", "w") as fh:
        fh.write("## Diagnostic A: decision-step risk MSE on recoverable-hazard sides (test), mean over seeds\n\n")
        fh.write(piv.to_markdown() + "\n\n## Full aggregate\n\n" + g.round(5).to_markdown(index=False) + "\n")
    cv = pd.DataFrame(curves)
    for W in sorted(cv.W.unique()):
        fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        for ax, m in zip(axs, ["b2", "b2_dense", "b4"]):
            for rd, gr in cv[(cv.W == W) & (cv.method == m)].groupby("readout"):
                a = np.array(gr.ret.tolist()); t = np.arange(a.shape[1])
                if rd.endswith("_T") or rd.endswith("_T_hc"):      # decision-step-only probes: single point
                    ax.errorbar([t[-1] + 0.3 * (list(RCOL).index(rd) % 3)], [a[:, -1].mean()], yerr=[a[:, -1].std()],
                                fmt="o", color=RCOL[rd], ms=6, label=rd)
                else:
                    ax.plot(t, a.mean(0), color=RCOL[rd], lw=1.8, label=rd)
            ax.set_yscale("log"); ax.axvline(2.5, color="#666666", lw=0.8, ls="--")
            _style(ax, f"{MNAME[m]} ({'full BPTT' if W == 0 else 'W=%d' % W})", "time step t", "risk MSE (recoverable hazards)")
        axs[-1].legend(fontsize=7, frameon=False, ncol=2)
        fig.tight_layout(); fig.savefig(f"{out}/diagA_retention_W{W}.png", dpi=140); plt.close(fig)
    print(piv.to_string())
    return df




def plots_bcd(out):
    COL = {"b2": "#f47230", "b2_dense": "#f2a600", "b4": "#ee7fac"}
    NAMES = {"b2": "B2 terminal", "b2_dense": "B2-dense", "b4": "B4 hindsight"}
    c = pd.read_csv(f"{out}/diagC_per_seed.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, H in zip(axs, [8, 32]):
        for m, g in c[c.H == H].groupby("method"):
            s = g.groupby("D")["head"]; mu = s.mean()
            ax.plot(mu.index, mu.values, color=COL[m], lw=2, marker="o", label=NAMES[m])
            ax.scatter(g.D, g["head"], color=COL[m], s=14, alpha=0.5)
        ax.axhline(0.523, color="#666666", ls="--", lw=0.8); ax.text(21, 0.6, "constant prior", fontsize=7, color="#666666")
        ax.set_yscale("log"); _style(ax, f"Diag C: own-head risk MSE vs delay (H={H}, full BPTT)", "silent-failure duration D", "risk MSE (recoverable hazards)")
    axs[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(f"{out}/diagC_risk_vs_D.png", dpi=140); plt.close(fig)
    d = pd.read_csv(f"{out}/diagD_per_seed.csv")
    pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, W in zip(axs, [0, 10]):
        for (m, g), col in zip(d[d.W == W].groupby("method"), pal):
            ax.scatter(g["head_tau0.3_cov"], g["head_tau0.3_coll"], color=col, s=22, alpha=0.5)
            ax.scatter(g["head_tau0.3_cov"].mean(), g["head_tau0.3_coll"].mean(), color=col, s=80, edgecolor="white", label=m)
        o = d[d.W == W]
        ax.scatter(o["oracle_tau0.3_cov"].mean(), o["oracle_tau0.3_coll"].mean(), marker="*", s=160, color="#191919", label="history oracle")
        ax.scatter(o["marginal_oracle_tau0.3_cov"].mean(), o["marginal_oracle_tau0.3_coll"].mean(), marker="X", s=90, color="#9c9c9c", label="marginal-risk oracle")
        ax.set_yscale("symlog", linthresh=0.01)
        _style(ax, f"Diag D: collision vs coverage (τ=0.3, {'full BPTT' if W == 0 else 'W=10'})", "coverage (fraction moved)", "collision rate")
    axs[1].legend(fontsize=7, frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig(f"{out}/diagD_collision_coverage.png", dpi=140); plt.close(fig)
    b = pd.read_csv(f"{out}/diagB_fixed_per_seed.csv"); b = b[b["mode"] == "intermittent"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); arms = ["sup_cur_shared", "sup_cur_sep", "sup_cur_ctx", "sup_fut", "sup_fut_ctx"]
    for i, lam in enumerate([1.0, 10.0]):
        g = b[b.lam == lam].groupby("method")["head"]; mu, sd = g.mean().reindex(arms), g.std().reindex(arms)
        ax.bar(np.arange(5) + (i - 0.5) * 0.38, mu, 0.36, yerr=sd, color=["#257de0", "#f47230"][i], label=f"λ={lam:g}", capsize=2)
    ax.set_xticks(range(5)); ax.set_xticklabels(["cur shared", "cur sep", "cur+ctx", "future", "future+ctx"], fontsize=8)
    ax.set_yscale("log"); _style(ax, "Diag B (intermittent, W=10, matched λ): own-head risk MSE", "", "risk MSE")
    ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(f"{out}/diagB_fixed_lambda.png", dpi=140); plt.close(fig)
    print("plots written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("which"); ap.add_argument("--out", default="exp/hsdl/diag_report")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    {"a": diag_a, "bcd": plots_bcd}[a.which](a.out)
