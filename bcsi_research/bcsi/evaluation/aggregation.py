"""Aggregation across seeds / tasks: means, standard errors, bootstrap CIs, Wilson bounds. Reads raw JSONL / NPZ
written by runners; never invents missing cells (missing -> reported as missing)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def mean_se(x):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], float)
    if len(x) == 0:
        return {"mean": None, "se": None, "n": 0}
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None, "n": int(len(x))}


def bootstrap_ci(x, level=0.95, B=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if len(x) < 2:
        return (None, None)
    m = rng.choice(x, size=(B, len(x))).mean(1)
    return float(np.quantile(m, (1 - level) / 2)), float(np.quantile(m, (1 + level) / 2))


def aggregate_runs(run_dirs, metric_keys):
    """Collect the LAST logged value of each metric per run (seed) and summarise. Missing runs are listed."""
    rows, missing = {}, []
    for d in map(Path, run_dirs):
        f = d / "metrics.jsonl"
        if not f.exists():
            missing.append(str(d)); continue
        last = {}
        for r in load_jsonl(f):
            last.update({k: r[k] for k in metric_keys if k in r})
        for k in metric_keys:
            rows.setdefault(k, []).append(last.get(k))
    return {"summary": {k: mean_se(v) for k, v in rows.items()}, "missing_runs": missing}
