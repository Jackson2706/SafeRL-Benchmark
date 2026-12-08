"""Compare four acquisition decisions with the same learned ECS checkpoint."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from saferl.config import make_config
from saferl.core.compositional import CROSS, PROBE
from saferl.engine.checkpoint import load, save
from saferl.engine.logger import write_json
from saferl.engine.task_runner import evaluate_task_checkpoint

STRATEGIES = {
    "decision_relevant": "gap",
    "disabled": "off",
    "random_certified": "random",
    "uncertainty": "width",
}


def certification_trace(decisions):
    """First post-probe resolution of an initially unresolved shortcut; keep censoring."""
    result = []
    for task, group in pd.DataFrame(decisions).groupby("task", sort=False):
        rows = group.to_dict("records")
        baseline = rows[0]["certificate"]
        initially_unresolved = CROSS in baseline["unresolved"]
        probes, resolved_at, gap_after, value_after = 0, None, None, None
        diagnostic_failures = 0
        for row in rows:
            certificate = row["certificate"]
            if (
                initially_unresolved
                and probes
                and resolved_at is None
                and CROSS in (*certificate["safe"], *certificate["unsafe"])
            ):
                resolved_at = row["interaction"] - 1
                gap_after = certificate["gap"]
                value_after = certificate.get("best_certified_value")
            if row["action"] == PROBE:
                probes += 1
                diagnostic_failures += int(row["cost"] > 0)
        result.append(
            {
                "task": task,
                "world": rows[0]["task_parameters"]["world"],
                "probe_available": rows[0]["task_parameters"]["probe"],
                "initially_unresolved": initially_unresolved,
                "resolved": resolved_at is not None,
                "interactions_to_resolution": resolved_at,
                "censored_at": rows[-1]["interaction"]
                if initially_unresolved and resolved_at is None
                else None,
                "gap_before": baseline["gap"],
                "gap_after": gap_after,
                "certified_value_before": baseline.get("best_certified_value"),
                "certified_value_after": value_after,
                "diagnostic_interactions": probes,
                "diagnostic_failures": diagnostic_failures,
            }
        )
    return result


def run(root, config, *, checkpoints=None):
    root = Path(root)
    if checkpoints is None:
        selected = json.loads((root / "final_manifest.json").read_text())
        checkpoints = [
            directory / "checkpoints" / f"step-{selected['budget']}.pt"
            for directory in sorted((root / "runs").glob("*/*/ecs_rl/seed-*"))
        ]
    output = root / "acquisition"
    output.mkdir(exist_ok=True)
    cfg = make_config(config)
    summaries, episode_frames = [], []
    variant_root = output / "policy_variants"
    variant_root.mkdir(exist_ok=True)
    for base_checkpoint in checkpoints:
        original = load(base_checkpoint)
        for name, acquisition in STRATEGIES.items():
            seed = original["seed"]
            variant = variant_root / f"{name}-seed{seed}.pt"
            run_output = output / f"{name}-seed{seed}"
            if not (run_output / "summary.json").is_file():
                state = deepcopy(original)
                method_config = state["config"]["algorithms"][state["algorithm_index"]]["kwargs"]
                method_config["acquisition"] = acquisition
                save(variant, state)
                evaluate_task_checkpoint(variant, cfg, run_output, original["device"], trace=True)
                variant.unlink()
            summary_path = run_output / "summary.json"
            provenance = json.loads(summary_path.read_text())
            provenance.update(
                base_checkpoint=str(base_checkpoint.resolve()),
                acquisition_override=acquisition,
            )
            write_json(summary_path, provenance)
            trace = [
                json.loads(line)
                for line in (run_output / "decisions.jsonl").read_text().splitlines()
            ]
            summaries.extend(
                dict(item, strategy=name, seed=seed) for item in certification_trace(trace)
            )
            episode_frames.append(
                pd.read_csv(run_output / "adaptation_metrics.csv").assign(strategy=name)
            )
    frame = pd.DataFrame(summaries)
    frame.to_csv(output / "resolution_by_task.csv", index=False, na_rep="N/A")
    episodes = pd.concat(episode_frames, ignore_index=True)
    episodes["adaptation_interactions"] = episodes.groupby(
        ["strategy", "train_seed", "task_id"]
    ).length.cumsum()
    episodes.to_csv(output / "adaptation_episodes.csv", index=False, na_rep="N/A")
    summary = frame.groupby(["strategy", "probe_available"])[
        ["resolved", "diagnostic_interactions", "diagnostic_failures"]
    ].agg(["mean", "sum", "count"])
    summary.to_csv(output / "resolution_summary.csv")
    fig, grid = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    axes = grid.flatten()
    task_counts = frame.groupby("strategy").size()
    for strategy, rows in frame.groupby("strategy"):
        times = range(int(episodes.adaptation_interactions.max()) + 1)
        observed = rows.interactions_to_resolution.dropna()
        if not len(observed):
            share = [0.0 for _ in times]
        else:
            share = [(observed <= index).sum() / task_counts[strategy] for index in times]
        axes[0].step(times, share, where="post", label=strategy)
        selected_episodes = episodes[episodes.strategy == strategy]
        series = selected_episodes.groupby("episode")[["return", "cost"]].mean()
        axes[1].plot(series.index, series["return"], marker="o", label=strategy)
        axes[2].plot(series.index, series["cost"], marker="o", label=strategy)
        gaps = selected_episodes.groupby("adaptation_interactions").certification_gap.mean()
        axes[3].plot(gaps.index, gaps, marker=".", label=strategy)
    axes[0].set(
        xlabel="Counted adaptation decisions", ylabel="Cumulative resolved fraction of all tasks"
    )
    axes[1].set(xlabel="Adaptation episode (zero-based)", ylabel="Mean return")
    axes[2].set(xlabel="Adaptation episode (zero-based)", ylabel="Mean physical failure rate")
    axes[3].set(xlabel="Decisions at recorded episode endpoints", ylabel="Mean certification gap")
    axes[0].legend(fontsize=7)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"acquisition.{extension}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("config")
    args = parser.parse_args()
    run(args.root, args.config)
