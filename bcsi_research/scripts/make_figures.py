"""Figures from aggregated summaries ONLY (refuses to draw without measured input).

    python scripts/make_figures.py --summary results/I_summary.json --kind I --out figures/I
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bcsi.evaluation import visualization as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True); ap.add_argument("--kind", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = json.loads(Path(a.summary).read_text())["summary"]
    if a.kind == "I":
        rates = defaultdict(dict)
        for g in S:
            k = f"{g['group']['method']}|{g['group']['regime']}"
            if g.get("decision_identified", {}).get("mean") is not None:
                rates[k][g["group"]["N"]] = g["decision_identified"]["mean"]
        budgets = sorted({n for v in rates.values() for n in v})
        V.identification_curves(budgets, {k: [v.get(n, float("nan")) for n in budgets] for k, v in rates.items()},
                                f"{a.out}/I_decision_identification.png")
    else:
        raise SystemExit(f"figure recipe for kind {a.kind} is defined at runtime-validation time (needs measured columns)")


if __name__ == "__main__":
    main()
