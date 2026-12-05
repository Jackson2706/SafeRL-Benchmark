"""Aggregate raw rows of an experiment into summary tables (reads only saved outputs; missing runs are listed).

    python scripts/aggregate.py --run-dirs runs/I_weak_alignment* --kind I --out results/I_summary.json
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bcsi.evaluation.aggregation import load_jsonl, mean_se  # noqa: E402

GROUP = {"I": ("regime", "M", "N", "method"), "J": ("type", "case", "method"), "J_missing": ("mechanism",),
         "H_synthetic": ("appearance", "N"), "H_trackB": ("status",), "K": ("status",)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dirs", nargs="+", required=True); ap.add_argument("--kind", required=True, choices=list(GROUP))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files, missing = [], []
    for pat in a.run_dirs:
        for d in glob.glob(pat) or [pat]:
            f = next((Path(d) / n for n in ("rows.jsonl", "decisions.jsonl") if (Path(d) / n).exists()), None)
            (files if f else missing).append(f or d)
    if not files:
        raise SystemExit(f"no raw results found (missing: {missing}); nothing aggregated")
    groups = defaultdict(list)
    for f in files:
        for r in load_jsonl(f):
            groups[tuple(r.get(k) for k in GROUP[a.kind])].append(r)
    out = []
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        num = {k for r in rows for k, v in r.items() if isinstance(v, (int, float, bool)) and not isinstance(v, str)}
        out.append({"group": dict(zip(GROUP[a.kind], key)), "n": len(rows),
                    **{k: mean_se([float(r[k]) for r in rows if r.get(k) is not None]) for k in sorted(num)}})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": out, "missing_runs": [str(m) for m in missing]}, indent=1))
    print(f"wrote {a.out} ({len(out)} groups, {len(missing)} missing run dirs)")


if __name__ == "__main__":
    main()
