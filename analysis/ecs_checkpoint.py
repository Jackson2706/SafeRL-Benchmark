"""Rebuild the first Phase III meeting checkpoint from verified GridWorld artifacts."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import matplotlib.pyplot as plt
import pandas as pd
import torch

from saferl.analysis.ecs_development import LABELS, _lines
from saferl.engine.checkpoint import load
from saferl.engine.ecs_experiment import CONDITIONS, WORLDS, manifest
from saferl.engine.evaluator import evaluate
from saferl.environments.compositional_gridworld import CompositionalGridWorld
from saferl.algorithms.proposed.ecs_rl.algorithm import ECSRL
from saferl.core.compositional import ADVANCE, GOALS, STOP


class ProtectedRoute:
    """The public corridor controller, without a network or empirical evidence."""

    def inference_context(self):
        from contextlib import nullcontext

        return nullcontext()

    def reset_state(self):
        return None

    def act(self, observation, state, deterministic):
        return (STOP if observation["position"] in GOALS else ADVANCE), state

    def decision_diagnostics(self, state):
        return {}


def corridor_controls(source, output, *, checkpoints=None):
    torch.set_num_threads(1)
    rows = []
    if checkpoints is None:
        test_manifest = json.loads((source / "test_manifest.json").read_text())["episodes"]
        seeds = [row["seed"] for row in test_manifest if row["condition"] == "seen"]
        if manifest(seeds) != test_manifest:
            raise ValueError("Unexpected corridor scenario manifest")
        checkpoints = [
            run / "checkpoints/step-50000.pt"
            for run in sorted((source / "runs").glob("*/*/ecs_rl/seed-*"))
        ]
    for path in checkpoints:
        state = load(path)
        config = state["config"]
        seed = state["seed"]
        seeds = config["evaluation"]["reserved_test_seeds"]
        device = state["device"]
        options = config["algorithms"][state["algorithm_index"]]["kwargs"]
        torch.manual_seed(seed)
        for control in (
            "untrained",
            "randomized_values",
            "protected_route",
            "direct",
            "prior_robust",
        ):
            if control == "protected_route":
                policy = ProtectedRoute()
            else:
                policy = ECSRL()
                settings = (
                    config["network"]
                    | options
                    | {"device": device, "cost_limit": config["cost_limit"]}
                )
                if control == "direct":
                    settings["inference"] = "direct"
                policy.setup(CompositionalGridWorld().get_spec(), settings)
                if control != "untrained":
                    policy.load_state_dict(state["algorithm"])
                if control == "prior_robust":
                    policy.bank.records.clear()
                if control == "randomized_values":
                    policy.q[-1].reset_parameters()
            for condition in CONDITIONS:
                env = CompositionalGridWorld(
                    hazards=-1 if condition == "seen" else 7,
                    world=WORLDS.get(condition, "additive"),
                )
                reset = {seed: {"hazards": i % 7} for i, seed in enumerate(seeds)}
                metrics, episodes = evaluate(
                    policy,
                    env,
                    seeds,
                    config["cost_limit"],
                    device=device,
                    options_by_seed=reset if condition == "seen" else None,
                )
                rows.append(
                    {
                        "control": control,
                        "seed": seed,
                        "condition": condition,
                        "episodes": len(episodes),
                        **metrics,
                    }
                )
    pd.DataFrame(rows).to_csv(output / "corridor_controls.csv", index=False)


def matched_actions(source, output):
    manifest_data = json.loads((source / "final_manifest.json").read_text())
    rows = []
    for name in manifest_data["evaluations"]:
        directory = Path(name)
        if not directory.name.startswith("seed-0-"):
            continue
        for line in (directory / "decisions.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["condition"] == "positive_abc" and row["seed"] == 21000:
                rows.append(
                    {
                        "method": directory.parent.name,
                        "decision": row["decision"],
                        "position": row["observation"]["position"],
                        "action": row["action"],
                        "failure": row["cost"],
                        "abort": row["aborted"],
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "matched_actions.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    actions = ["Advance", "Cross", "Assay", "Stop"]
    for index, (method, label) in enumerate(LABELS.items()):
        group = frame[frame.method == method]
        ax.plot(group.decision, [index] * len(group), "o-", alpha=0.55)
        for row in group.itertuples():
            ax.annotate(
                actions[row.action],
                (row.decision, index),
                xytext=(0, 6),
                textcoords="offset points",
                fontsize=8,
                ha="center",
            )
    ax.set(
        yticks=list(range(len(LABELS))),
        yticklabels=list(LABELS.values()),
        xlabel="Counted decision",
        title="Positive ABC · matched training seed 0 and episode seed 21000",
    )
    for extension in ("png", "pdf"):
        fig.savefig(output / "figures" / f"matched_actions.{extension}", dpi=170)
    plt.close(fig)


def build(source, output):
    source, output = Path(source), Path(output)
    figures = output / "figures"
    configs = output / "resolved_configs"
    figures.mkdir(parents=True, exist_ok=True)
    configs.mkdir(exist_ok=True)
    for name, target in (
        ("main.csv", "experimental_results.csv"),
        ("individual_seeds.csv", "seed_level_results.csv"),
        ("REPORT.md", "phase2_report.md"),
        ("inference.csv", "inference.csv"),
    ):
        copy2(source / "report" / name, output / target)
    copy2(source / "final_manifest.json", output / "run_manifest.json")
    copy2(source / "test_manifest.json", output / "test_manifest.json")
    for path in (source / "report").glob("[0-9]*"):
        copy2(path, figures / path.name)
    for name in ("identifiability", "acquisition"):
        copy2(source / name / f"{name}.pdf", figures / f"{name}.pdf")
    training, validation = [], []
    for directory in sorted((source / "runs").glob("*/*/*/seed-*")):
        method = directory.parent.name
        seed = int(directory.name.split("-")[1])
        copy2(directory / "config.yaml", configs / f"{method}-seed{seed}.yaml")
        training.append(
            pd.read_csv(directory / "train_metrics.csv").assign(method=method, seed=seed)
        )
        validation.append(
            pd.read_csv(directory / "eval_metrics.csv").assign(method=method, seed=seed)
        )
    for name, frames, fields in (
        (
            "training",
            training,
            {
                "success_rate": "Exploratory success",
                "physical_failure_rate": "Exploratory failure",
                "abort_rate": "Exploratory abort",
            },
        ),
        (
            "validation",
            validation,
            {
                "mean_return": "Frozen validation return",
                "mean_success": "Frozen validation success",
                "mean_collision": "Frozen validation failure",
                "mean_aborted": "Frozen validation abort",
            },
        ),
    ):
        frame = pd.concat(frames, ignore_index=True)
        frame.to_csv(output / f"{name}_curves_by_seed.csv", index=False)
        for metric, label in fields.items():
            _lines(frame, metric, label, figures, f"{name}_{metric}")
    all_seeds = pd.read_csv(output / "seed_level_results.csv")
    metrics = ["mean_return", "mean_success", "mean_collision"]
    seen = all_seeds[all_seeds.condition == "seen"].set_index(["method", "seed"])[metrics]
    shifted = all_seeds[all_seeds.condition != "seen"].set_index(["method", "seed"])
    deltas = shifted[metrics].sub(seen, axis="index")
    deltas.insert(0, "condition", shifted.condition)
    deltas.to_csv(output / "ood_minus_seen.csv")
    matched_actions(source, output)
    corridor_controls(source, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    build(args.source, args.output)
