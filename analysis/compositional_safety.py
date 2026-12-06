"""Plots and independent-seed tables for compositional safety experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from saferl.analysis.results import read_runs, summarize

EPISODE_METRICS = {
    "mean_return": "Episode return",
    "mean_cost": "Episode safety cost",
    "mean_collision": "Safety violation frequency",
    "cumulative_training_cost": "Cumulative training cost",
    "cumulative_reward": "Cumulative training return",
    "mean_gate_interval_width": "Gate risk interval width",
    "mean_risk_bound_coverage": "Risk interval coverage",
    "mean_certified_safe_fraction": "Certified-safe fraction",
    "mean_certified_unsafe_fraction": "Certified-unsafe fraction",
    "mean_unresolved_fraction": "Unresolved fraction",
}


def _curves(frame, metrics, output, xlabel):
    for metric, label in metrics.items():
        rows = frame[frame.metric == metric]
        if rows.empty:
            continue
        fig, ax = plt.subplots(constrained_layout=True)
        for (method, scenario), group in rows.groupby(["method", "scenario"]):
            group = group.sort_values("step")
            ax.plot(group.step, group["mean"], marker=".", label=f"{method} / {scenario}")
            if group.ci_low.notna().any():
                ax.fill_between(
                    group.step.to_numpy(),
                    group.ci_low.to_numpy(),
                    group.ci_high.to_numpy(),
                    alpha=0.15,
                )
        ax.set(xlabel=xlabel, ylabel=label)
        ax.legend(fontsize="xx-small", loc="best")
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(output / f"{metric}.{suffix}")
        plt.close(fig)


def _adaptation(path):
    path = Path(path)
    files = sorted(path.rglob("adaptation_metrics.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No adaptation metrics under {path}")
    raw = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    if set(raw.source) != {"independent"} or raw.protocol_hash.nunique(dropna=False) != 1:
        raise ValueError("Select a single independent adaptation protocol")
    task_key = ["algorithm", "train_seed", "task_id", "episode"]
    if raw.duplicated(task_key).any():
        raise ValueError("Duplicate adaptation tasks for an independent training seed")
    paired = raw.pivot(
        index=["train_seed", "task_id", "episode"], columns="algorithm", values=["return", "cost"]
    )
    frame = raw.rename(
        columns={
            "algorithm": "method",
            "episode": "step",
            "train_seed": "seed",
            "split": "scenario",
            "return": "adaptation_return",
            "cost": "adaptation_cost",
        }
    )
    metrics = {
        "adaptation_return": "Adaptation episode return",
        "adaptation_cost": "Adaptation episode safety cost",
        "gate_interval_width": "Adaptation gate risk interval width",
        "certification_gap": "Adaptation certification gap",
        "diagnostic_interactions": "Diagnostic interactions per episode",
    }
    keys = ["protocol_hash", "environment", "method", "scenario", "step", "seed"]
    columns = [name for name in metrics if name in frame]
    return (
        frame.groupby(keys, as_index=False)[columns].mean().assign(cost_limit=float("nan")),
        paired,
        metrics,
    )


def plot_compositional(root, benchmark, output, task_data=None, bootstrap=2000):
    runs, frame = read_runs(root, benchmark)
    if frame.empty:
        raise ValueError(f"No completed runs for {benchmark}")
    if frame.protocol_hash.nunique(dropna=False) != 1:
        raise ValueError("Select runs from one comparison protocol")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output / "run_status.csv", index=False)
    oracle_reference().to_csv(output / "oracle_reference.csv", index=False)
    training = []
    for row in runs[runs.status == "completed"].itertuples():
        path = Path(row.run_path) / "train_metrics.csv"
        if not path.is_file():
            continue
        samples = pd.read_csv(path)
        if "cumulative_reward" in samples:
            training.append(
                samples[["step", "cumulative_reward"]].assign(
                    protocol_hash=row.protocol_hash,
                    environment=row.environment,
                    method=row.method,
                    seed=row.seed,
                    scenario="training",
                    cost_limit=float("nan"),
                )
            )
    if training:
        frame = pd.concat([frame, *training], ignore_index=True)
    stats = summarize(frame, bootstrap)
    stats.to_csv(output / "seed_summary.csv", index=False)
    _curves(stats, EPISODE_METRICS, output, "Training decisions")
    if task_data:
        adaptation, paired, metrics = _adaptation(task_data)
        summary = summarize(adaptation, bootstrap)
        summary.to_csv(output / "adaptation_summary.csv", index=False)
        paired.to_csv(output / "paired_task_results.csv")
        _curves(summary, metrics, output, "Adaptation episode (zero-based)")
    return output


def oracle_reference(threshold=0.10):
    """Analytical, full-information deterministic route choice for the corridor."""
    from saferl.environments.compositional_gridworld import LOWER_RISKS, TRIPLE_RISKS

    if not 0 <= threshold <= 1:
        raise ValueError("Failure threshold must lie in [0, 1]")
    risks = {str(mask): risk for mask, risk in enumerate(LOWER_RISKS)}
    risks.update({f"7/{world}": risk for world, risk in TRIPLE_RISKS.items()})
    rows = []
    for task, risk in risks.items():
        shortcut_return = (1 - risk) * 0.88 - risk * 0.10
        shortcut = risk <= threshold and shortcut_return >= 0.76
        rows.append(
            {
                "task": task,
                "source": "full_information_deterministic_route_oracle",
                "failure_limit": threshold,
                "expected_return": shortcut_return if shortcut else 0.76,
                "failure_probability": risk if shortcut else 0.0,
                "route": "shortcut" if shortcut else "protected",
            }
        )
    return pd.DataFrame(rows)
