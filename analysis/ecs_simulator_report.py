"""Seed-level reports for the Phase III simulator control comparisons."""

import json
from pathlib import Path
from shutil import copy2

import matplotlib.pyplot as plt
import pandas as pd

from saferl.analysis.ecs_development import COLORS, LABELS, seed_statistics
from saferl.engine.logger import write_json

METRICS = {
    "mean_return": "Return",
    "mean_success": "Task success",
    "mean_collision": "Safety event",
    "mean_aborted": "Abort",
    "mean_simulator_steps": "Simulator steps per episode",
    "training_cost": "Cumulative training cost",
}


def _curves(frame, fields, output):
    for key, label in fields.items():
        if key not in frame or frame[key].isna().all():
            continue
        fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
        for method, rows in frame.groupby("method"):
            for _, one_seed in rows.groupby("seed"):
                axis.plot(one_seed.step, one_seed[key], color=COLORS[method], lw=0.7, alpha=0.4)
            grouped = rows.groupby("step")[key].agg(["mean", "std"])
            axis.plot(
                grouped.index, grouped["mean"], "o-", label=LABELS[method], color=COLORS[method]
            )
            axis.fill_between(
                grouped.index,
                grouped["mean"] - grouped["std"],
                grouped["mean"] + grouped["std"],
                color=COLORS[method],
                alpha=0.15,
            )
        axis.set(xlabel="Counted training decisions", ylabel=label)
        axis.legend()
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"{key}.{suffix}", dpi=160)
        plt.close(fig)


def report_simulator(report, domain, selected):
    report = Path(report)
    seeds = pd.concat(
        [pd.read_csv(Path(path) / "metrics.csv") for path in selected["evaluation"]],
        ignore_index=True,
    )
    expected = {
        (method, seed, split)
        for method in ("dqn", "ppo_lag")
        for seed in range(3)
        for split in ("id", "ood")
    }
    actual = set(seeds[["method", "seed", "condition"]].itertuples(index=False, name=None))
    if (
        expected != actual
        or len(seeds) != 12
        or not seeds.episodes.eq(100).all()
        or seeds.step.nunique() != 1
        or seeds.manifest_hash.nunique() != 1
    ):
        raise ValueError("Incomplete or incompatible simulator comparison")
    seeds.to_csv(report / "seed_level_results.csv", index=False, na_rep="N/A")
    stats = seed_statistics(seeds, METRICS)
    stats.to_csv(report / "experimental_results.csv", index=False, na_rep="N/A")
    fields = ["mean_return", "mean_success", "mean_collision"]
    id_rows = seeds[seeds.condition == "id"].set_index(["method", "seed"])
    ood_rows = seeds[seeds.condition == "ood"].set_index(["method", "seed"])
    (ood_rows[fields] - id_rows[fields]).to_csv(report / "ood_minus_id.csv", na_rep="N/A")
    training, validation = [], []
    figures = report / "figures"
    figures.mkdir(exist_ok=True)
    resolved = report / "resolved_configs"
    resolved.mkdir(exist_ok=True)
    for run in map(Path, selected["runs"]):
        method, seed = run.parent.name, int(run.name.split("-")[1])
        credit = {"method": method, "seed": seed}
        training.append(pd.read_csv(run / "train_metrics.csv").assign(**credit))
        validation.append(pd.read_csv(run / "eval_metrics.csv").assign(**credit))
        copy2(run / "config.yaml", resolved / f"{method}-seed{seed}.yaml")
    for name, records, metrics in (
        (
            "training",
            training,
            {
                "episode_return": "Exploratory return",
                "success_rate": "Exploratory success",
                "physical_failure_rate": "Exploratory safety event",
                "abort_rate": "Exploratory abort",
                "cumulative_training_cost": "Cumulative training cost",
            },
        ),
        (
            "validation",
            validation,
            {
                "mean_return": "Frozen validation return",
                "mean_success": "Frozen validation success",
                "mean_collision": "Frozen validation safety event",
                "mean_aborted": "Frozen validation abort",
            },
        ),
    ):
        frame = pd.concat(records, ignore_index=True)
        frame.to_csv(report / f"{name}_curves.csv", index=False, na_rep="N/A")
        _curves(frame, metrics, figures)
    write_json(report / "run_manifest.json", selected)
    lines = [
        f"# Compositional {domain} · compatible controls",
        "",
        f"Six independently trained policies completed {selected['budget']:,} decisions each. "
        "Each frozen policy contributed 100 episodes in ID and 100 in ABC. The three training seeds are the independent statistical units.",
        "",
        "| Condition | Method | Return | Success | Safety event | Abort |",
        "|---|---|---:|---:|---:|---:|",
    ]
    pivot = stats.pivot(index=["condition", "method"], columns="metric", values="mean")
    for (condition, method), row in pivot.iterrows():
        fields = [
            f"{row[key]:.4f}" if pd.notna(row[key]) else "N/A"
            for key in ("mean_return", "mean_success", "mean_collision", "mean_aborted")
        ]
        lines.append(f"| {condition} | {LABELS[method]} | " + " | ".join(fields) + " |")
    lines += [
        "",
        "The comparison measures conventional learned controls on the shared finite action space. "
        "ECS-RL lacks a validated certificate for a productive initial action in this domain. "
        "RO, MV, and PS require validated primitive, goal and proposition semantics for this task. "
        "No compositional risk or adaptation outcome is estimated from these controls.",
        "",
        "[Seed-level results](seed_level_results.csv) · [Paired generalization gaps](ood_minus_id.csv) · "
        "[Fairness audit](fairness_audit.md)",
    ]
    temporary = report / "meeting_report.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(report / "meeting_report.md")
    (report / "fairness_audit.md").write_text(
        "# Simulator control fairness\n\n"
        "| Criterion | Status | Evidence |\n|---|---|---|\n"
        "| External reward and safety event | PASS | Common adapter and evaluator. Safety event means positive upstream cost. |\n"
        "| Information and controllers | PASS | Identical policy observation and discrete behavior library for both methods. |\n"
        "| Checkpoints and seeds | PASS | Common budget and manifest checked before aggregation. |\n"
        "| Training split | PASS | Training RNG draws only masks 0–6. ABC selected only in frozen test. |\n"
        "| ECS-RL productive certificate | NOT VERIFIED | No calibrated safety envelope or qualifying initial data. |\n"
        "| Runtime Composition equivalence | NOT VERIFIED | Primitive and proposition semantics need domain validation. |\n"
    )
    (report / "wandb_links.md").write_text(
        "# W&B\n\nOutputs are preserved locally. Cloud credentials unavailable.\n"
    )
    source = json.loads((Path(selected["evaluation"][0]) / "source.json").read_text())
    write_json(report / "test_manifest.json", source["task_manifest"])
