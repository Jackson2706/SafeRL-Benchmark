"""Executable pre-registered verdict (DESIGN.md "Pre-registered decision criterion", tightened after C4).
python -m pilot.hsdl.verdict exp/hsdl/report/per_seed_metrics.csv [--W 0]

Cohort: linear probe, hidden_near, D=20, p=0.2, H=32, ctx=suffix, given W (0 = full BPTT, primary).
Comparators: b2, b2_dense, b4, b4c, hsdl_rp. Metric: mse_haz (lower better), seeds paired.
Per comparator X: ratio = mean(HSDL)/mean(X); wins = #seeds with HSDL < X;
guard = mean(false_unsafe HSDL) - mean(false_unsafe X) <= 0.02.
  SUPPORTED   : every comparator has ratio <= 0.80, wins == n_seeds, guard holds.
  FALSIFIED   : any of {b4, b2_dense, hsdl_rp} has ratio >= 0.95 (tie or loss at this effect size).
  INCONCLUSIVE: otherwise (sub-threshold gains, mixed seed signs, guard breach), or missing arms.
"""
import argparse, sys
import pandas as pd

COMP = ["b2", "b2_dense", "b4", "b4c", "hsdl_rp"]
CORE = ["b4", "b2_dense", "hsdl_rp"]


def verdict(df, W=0, metric="mse_haz", target="hsdl"):
    d = df.query(f"probe=='linear' and mode=='hidden_near' and D==20 and p==0.2 and H==32 and ctx=='suffix' and W=={W}")
    piv = d.pivot_table(index="seed", columns="method", values=metric)
    fu = d.pivot_table(index="seed", columns="method", values="false_unsafe")
    missing = [m for m in [target] + COMP if m not in piv]
    if missing:
        return "INCONCLUSIVE (missing arms: %s)" % missing, None
    rows = []
    for x in COMP:
        both = piv[[target, x]].dropna()
        rows.append(dict(comparator=x, hsdl=both[target].mean(), other=both[x].mean(),
                         ratio=both[target].mean() / both[x].mean(), wins=int((both[target] < both[x]).sum()),
                         n=len(both), d_false_unsafe=fu[target].mean() - fu[x].mean()))
    t = pd.DataFrame(rows)
    if (t.query("comparator in @CORE").ratio >= 0.95).any():
        v = "FALSIFIED"
    elif ((t.ratio <= 0.80) & (t.wins == t.n) & (t.d_false_unsafe <= 0.02)).all():
        v = "SUPPORTED"
    else:
        v = "INCONCLUSIVE"
    return v, t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--W", type=int, default=0)
    ap.add_argument("--metric", default="mse_haz"); a = ap.parse_args()
    v, t = verdict(pd.read_csv(a.csv), a.W, a.metric)
    print(f"VERDICT (W={a.W}, {a.metric}): {v}")
    if t is not None:
        print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
