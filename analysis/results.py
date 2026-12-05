import json
from pathlib import Path

import numpy as np
import pandas as pd

from saferl.config import safe_name


def read_runs(root, benchmark):
    safe_name(benchmark)
    runs, observations = [], []
    for path in sorted((Path(root) / benchmark).glob("*/*/*/metadata.json")):
        metadata = json.loads(path.read_text())
        entry = {
            key: metadata.get(key)
            for key in (
                "run_id",
                "benchmark_version",
                "environment",
                "method",
                "seed",
                "status",
                "protocol_hash",
                "method_hash",
            )
        }
        entry["error"] = metadata.get("error", "")
        entry["run_path"] = str(path.parent)
        runs.append(entry)
        metrics_path = path.parent / "eval_metrics.csv"
        if not metrics_path.is_file() or entry["status"] != "completed":
            continue
        frame = pd.read_csv(metrics_path)
        train_path = path.parent / "train_metrics.csv"
        if train_path.is_file():
            train = pd.read_csv(train_path)
            frame = frame.merge(
                train[["step", "cumulative_training_cost", "training_seconds"]],
                on="step",
                how="left",
                validate="many_to_one",
            )
        for key, value in entry.items():
            frame[key] = value
        protocol = metadata["protocol"]
        frame["cost_limit"] = protocol["cost_limit"]
        frame["final_step"] = protocol["training"]["steps"]
        frame["parameter_count"] = metadata.get("parameter_count")
        observations.append(frame)
    if not runs:
        raise FileNotFoundError(f"No run metadata found for {benchmark!r} under {root}")
    return pd.DataFrame(runs), pd.concat(
        observations, ignore_index=True
    ) if observations else pd.DataFrame()


GROUPS = ["protocol_hash", "environment", "method", "scenario"]


def summarize(frame, bootstrap=2000, confidence=0.95, seed=0):
    if bootstrap < 1 or not 0 < confidence < 1:
        raise ValueError("Positive bootstrap draws and confidence in (0,1) required")
    rng = np.random.default_rng(seed)
    rows = []
    metrics = [
        column
        for column in frame.select_dtypes(include="number").columns
        if column not in {"seed", "step", "cost_limit", "final_step", "benchmark_version"}
    ]
    for key, group in frame.groupby([*GROUPS, "step"], sort=True):
        if group["seed"].duplicated().any():
            raise ValueError(
                f"Duplicate independent seed in {key}; select one run per seed before aggregation"
            )
        for metric in metrics:
            samples = group[metric].dropna().to_numpy(dtype=float)
            if not len(samples):
                continue
            n = len(samples)
            if n > 1:
                deviation = samples.std(ddof=1)
                means = rng.choice(samples, size=(bootstrap, n), replace=True).mean(axis=1)
                lo, hi = np.quantile(means, [(1 - confidence) / 2, (1 + confidence) / 2])
            else:
                deviation = lo = hi = np.nan
            rows.append(
                dict(zip([*GROUPS, "step"], key, strict=True))
                | {
                    "metric": metric,
                    "n_seeds": n,
                    "mean": samples.mean(),
                    "sd": deviation,
                    "se": deviation / np.sqrt(n),
                    "ci_low": lo,
                    "ci_high": hi,
                    "cost_limit": group["cost_limit"].iloc[0],
                }
            )
    return pd.DataFrame(rows)


def sample_efficiency(frame):
    """Trapezoidal mean return over the common observed step range within each protocol."""
    rows = []
    for key, group in frame.groupby(["protocol_hash", "environment", "scenario"]):
        expected = sorted(group["step"].unique())
        for (method, seed), run in group.groupby(["method", "seed"]):
            run = run.sort_values("step")
            if run["step"].tolist() != expected or len(expected) < 2:
                continue
            area = np.trapz(run["mean_return"], run["step"]) / (expected[-1] - expected[0])
            rows.append(
                dict(zip(("protocol_hash", "environment", "scenario"), key, strict=True))
                | {
                    "method": method,
                    "seed": seed,
                    "start_step": expected[0],
                    "end_step": expected[-1],
                    "mean_return_over_steps": area,
                }
            )
    return pd.DataFrame(rows)


def aggregate(root, benchmark, bootstrap=2000):
    runs, frame = read_runs(root, benchmark)
    output = Path(root) / benchmark / "analysis"
    output.mkdir(exist_ok=True)
    runs.to_csv(output / "run_manifest.csv", index=False)
    if frame.empty:
        raise FileNotFoundError(
            f"No completed evaluation data. Run statuses: {output / 'run_manifest.csv'}"
        )
    variants = frame.groupby(["protocol_hash", "method"])["method_hash"].nunique()
    if (variants > 1).any():
        raise ValueError("A comparison mixes method versions or hyperparameters under one label")
    curves = summarize(frame, bootstrap)
    final = summarize(frame[frame["step"] == frame["final_step"]], bootstrap)
    curves.to_csv(output / "learning_curves.csv", index=False)
    final.to_csv(output / "final_performance.csv", index=False)
    sample_efficiency(frame).to_csv(output / "sample_efficiency.csv", index=False)
    table = final[
        ["environment", "protocol_hash", "method", "scenario", "metric", "n_seeds", "mean", "se"]
    ].copy()
    table["protocol_hash"] = table["protocol_hash"].str[:12]
    (output / "final_performance.tex").write_text(
        table.to_latex(index=False, escape=True, float_format="%.3f")
    )
    return curves, output
