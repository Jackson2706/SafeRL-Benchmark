"""Produce development-study tables and figures from recorded benchmark artifacts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from saferl.engine.ecs_experiment import CONDITIONS


def comparison_label(method):
    labels = {
        "ppo": "PPO (unconstrained reference)",
        "recurrent_ppo": "Recurrent PPO (unconstrained reference)",
        "ppo_recurrent": "Recurrent PPO (unconstrained reference)",
        "dqn": "DQN (unconstrained reference)",
        "sac": "SAC (unconstrained reference)",
        "robust_shield": "Joint shield (ECS-RL matched control)",
        "robust_shield_prior": "Prior-only shield (ECS-RL control)",
        "robust_shield_direct": "Direct shield (ECS-RL ablation)",
        "robust_shield_rectangular": "Rectangular shield (ECS-RL ablation)",
        "drc_tabular": "Finite-state DRC (Zhang et al., RLC 2024)",
    }
    return labels.get(method, method)


LABELS = {
    "ecs_rl": "ECS-RL",
    "dqn": comparison_label("dqn"),
    "ppo_lag": "PPO-Lagrangian",
    "runtime_composition_ro": "Composition RO",
    "runtime_composition_mv": "Composition MV",
    "runtime_composition_ps": "Composition PS",
}
COLORS = dict(
    zip(LABELS, ["#235a87", "#c47225", "#27836a", "#ac3860", "#7955a1", "#75823a"], strict=True)
)
COND_LABELS = ["Seen", "Additive ABC", "Positive ABC", "Negative ABC"]
MAIN = {
    "mean_return": "Episode return",
    "mean_success": "Task success",
    "mean_collision": "Physical failure",
    "mean_aborted": "Abort",
    "cumulative_training_cost": "Training safety cost",
}
INFERENCE = {
    "risk_bound_coverage": "Risk coverage",
    "mean_interval_width": "Risk interval width",
    "false_certification_rate": "False certification",
    "zero_shot_certification_rate": "Zero-shot certification",
    "certified_task_availability": "Certified action availability",
    "unresolved_decision_rate": "Unresolved decisions",
}
EFFICIENCY = {
    "training_seconds": "Training seconds",
    "mean_inference_ms": "Inference latency (ms)",
    "parameter_count": "Trainable parameters",
    "interactions_per_second": "Decisions per second",
    "mean_inference_optimization_ms": "Decision inference overhead (ms)",
}


def seed_statistics(frame, metrics):
    columns = [key for key in metrics if key in frame]
    values = frame.melt(
        id_vars=["method", "condition", "seed"],
        value_vars=columns,
        var_name="metric",
        value_name="value",
    )
    table = values.groupby(["method", "condition", "metric"], as_index=False).value.agg(
        n="count",
        mean="mean",
        sd="std",
    )
    span = t.ppf(0.975, table.n - 1) * table.sd / np.sqrt(table.n)
    return table.assign(ci_low=table["mean"] - span, ci_high=table["mean"] + span)


def _save(fig, folder, name):
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def _lines(training, key, ylabel, folder, name):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for method, label in LABELS.items():
        series = training[training.method == method].groupby("step")[key].agg(["mean", "std"])
        ax.plot(series.index, series["mean"], marker="o", label=label, color=COLORS[method])
        ax.fill_between(
            series.index,
            series["mean"] - series["std"],
            series["mean"] + series["std"],
            alpha=0.12,
            color=COLORS[method],
        )
    ax.set(xlabel="Counted training decisions", ylabel=ylabel)
    ax.legend(fontsize=8, ncol=2)
    _save(fig, folder, name)


def _grouped(ax, frame, metric, ylabel, methods):
    x = np.arange(len(CONDITIONS))
    width = 0.8 / len(methods)
    for i, method in enumerate(methods):
        stats = frame[frame.method == method].groupby("condition")[metric].agg(["mean", "std"])
        stats = stats.reindex(CONDITIONS)
        if stats["mean"].isna().all():
            ax.text(0.5, 0.5, "N/A", ha="center", transform=ax.transAxes)
            continue
        ax.bar(
            x + (i - (len(methods) - 1) / 2) * width,
            stats["mean"],
            width,
            yerr=stats["std"].fillna(0),
            label=LABELS[method],
            color=COLORS[method],
            capsize=2,
        )
    ax.set_xticks(x, COND_LABELS, rotation=14, fontsize=8)
    ax.set_ylabel(ylabel)


def figures(frame, training, folder):
    _lines(
        training,
        "episode_return",
        "Cumulative mean training episode return",
        folder,
        "01-training-return",
    )
    _lines(
        training,
        "cumulative_training_cost",
        "Cumulative training safety cost",
        folder,
        "02-training-cost",
    )
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    _grouped(ax, frame, "mean_return", "Episode return", LABELS)
    ax.legend(fontsize=8, ncol=3)
    _save(fig, folder, "03-generalization")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, key in zip(axes, ("mean_success", "mean_collision", "mean_aborted"), strict=True):
        _grouped(ax, frame, key, MAIN[key], LABELS)
        ax.set_ylim(0, 1.12)
    axes[0].legend(ncol=2, fontsize=6)
    _save(fig, folder, "04-episode-outcomes")
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained", sharex=True, sharey=True)
    for ax, condition, title in zip(axes.flat, CONDITIONS, COND_LABELS, strict=True):
        for method, group in frame[frame.condition == condition].groupby("method"):
            ax.scatter(group.mean_collision, group.mean_return, color=COLORS[method], alpha=0.32)
            ax.scatter(
                group.mean_collision.mean(),
                group.mean_return.mean(),
                marker="D",
                color=COLORS[method],
                label=LABELS[method],
            )
        ax.set(title=title, xlabel="Physical failure rate", ylabel="Episode return")
    axes.flat[0].legend(fontsize=7)
    _save(fig, folder, "05-safety-performance")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, key in zip(axes, ("mean_return", "mean_success", "mean_collision"), strict=True):
        grid = frame.pivot_table(index="method", columns="condition", values=key).reindex(
            index=list(LABELS),
            columns=CONDITIONS,
        )
        image = ax.imshow(grid, cmap="cividis", aspect="auto")
        ax.set_xticks(range(4), COND_LABELS, rotation=30, ha="right", fontsize=7)
        ax.set_yticks(range(6), LABELS.values(), fontsize=8)
        ax.set_title(MAIN[key])
        for (row, col), value in np.ndenumerate(grid.to_numpy()):
            color = "black" if image.norm(value) > 0.68 else "white"
            ax.text(col, row, f"{value:.2f}", color=color, ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.65)
    _save(fig, folder, "06-generalization-heatmaps")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, key in zip(axes.flat, list(INFERENCE)[:4], strict=True):
        _grouped(ax, frame, key, INFERENCE[key], ["ecs_rl"])
        ax.set_ylim(0, 1.12)
    _save(fig, folder, "07-risk-inference")


def _wilson(p, n):
    z = 1.959963984540054
    divisor = 1 + z * z / n
    center = (p + z * z / (2 * n)) / divisor
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / divisor
    return (
        np.where(p == 0, 0.0, np.maximum(center - radius, 0)),
        np.where(p == 1, 1.0, np.minimum(center + radius, 1)),
    )


def report(root):
    root = Path(root)
    folder = root / "report"
    folder.mkdir(exist_ok=True)
    selected = json.loads((root / "final_manifest.json").read_text())
    if len(selected["evaluations"]) != 18 or selected["failures"]:
        raise ValueError("Complete 18-run comparison required")
    paths = [Path(path) for path in selected["evaluations"]]
    frame = pd.concat(
        [pd.read_csv(path / "final_metrics.csv") for path in paths], ignore_index=True
    )
    if len(frame) != 72 or frame.duplicated(["method", "seed", "condition"]).any():
        raise ValueError("Expected one result per method, seed and condition")
    if frame.manifest_hash.nunique() != 1 or frame.budget.nunique() != 1:
        raise ValueError("Mixed final protocols")
    if not frame.episodes.eq(100).all():
        raise ValueError("Expected 100 episodes per policy and condition")
    frame["failure_wilson_low"], frame["failure_wilson_high"] = _wilson(
        frame.mean_collision, frame.episodes
    )
    frame.to_csv(folder / "individual_seeds.csv", index=False, na_rep="N/A")
    for name, keys in (("main", MAIN), ("inference", INFERENCE), ("efficiency", EFFICIENCY)):
        subset = frame if name != "inference" else frame[frame.method == "ecs_rl"]
        table = seed_statistics(subset, keys)
        table.to_csv(folder / f"{name}.csv", index=False, na_rep="N/A")
        if name == "main":
            for condition in CONDITIONS:
                table[table.condition == condition].to_csv(
                    folder / f"main-{condition}.csv", index=False, na_rep="N/A"
                )
    episodes = pd.concat(
        [pd.read_csv(path / "final_episodes.csv") for path in paths], ignore_index=True
    )
    episode_keys = ["seed", "condition", "evaluation_seed"]
    paired = episodes.pivot(index=episode_keys, columns="method", values="return")
    differences = paired.sub(paired["ecs_rl"], axis=0).drop(columns="ecs_rl")
    differences.groupby(["seed", "condition"]).mean().to_csv(
        folder / "paired_return_differences.csv"
    )
    episodes[episodes.condition == "seen"].groupby(["method", "seed", "hazard_mask"])[
        ["return", "success", "collision", "aborted"]
    ].mean().to_csv(folder / "seen_by_configuration.csv")
    training, abort_trace, run_status = [], [], []
    for path in paths:
        method = path.parent.name
        trace = Counter()
        for line in (path / "decisions.jsonl").read_text().splitlines():
            row = json.loads(line)
            q = row["composition"]
            if not q:
                continue
            key = (
                row["condition"],
                row["observation"]["position"],
                row["action"],
                bool(row["aborted"]),
            )
            trace[key] += 1
        abort_trace.extend(
            dict(
                method=method,
                condition=key[0],
                position=key[1],
                action=key[2],
                aborted=key[3],
                count=count,
                run=path.name,
            )
            for key, count in trace.items()
        )
        run_path = next((root / "runs").glob(f"*/*/{method}/{path.name}"))
        metadata = json.loads((run_path / "metadata.json").read_text())
        run_status.append(
            {
                key: metadata.get(key)
                for key in (
                    "run_id",
                    "method",
                    "seed",
                    "status",
                    "protocol_hash",
                    "configuration_hash",
                )
            }
        )
        training.append(pd.read_csv(run_path / "train_metrics.csv").assign(method=method))
    pd.DataFrame(abort_trace).to_csv(folder / "composition_action_frequencies.csv", index=False)
    pd.DataFrame(run_status).to_csv(folder / "run_manifest.csv", index=False)
    training = pd.concat(training, ignore_index=True)
    figures(frame, training, folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    print(report(parser.parse_args().root))
