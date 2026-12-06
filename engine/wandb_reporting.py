"""Export existing local experiment records to W&B without affecting training."""

import csv
import json
import os
from pathlib import Path

from saferl.engine.logger import write_json

EVAL_NAMES = {
    "mean_return": "return",
    "mean_success": "success_rate",
    "mean_collision": "physical_failure_rate",
    "mean_aborted": "abort_rate",
}
INFERENCE_NAMES = {
    "risk_bound_coverage": "risk_bound_coverage",
    "mean_interval_width": "mean_interval_width",
    "false_certification_rate": "false_certification_rate",
    "zero_shot_certification_rate": "zero_shot_certification_rate",
    "unresolved_decision_rate": "unresolved_rate",
    "mean_model_conflict_rate": "model_conflict_rate",
    "mean_solver_failure_rate": "solver_failure_rate",
}


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _numeric(row, names, prefix):
    return {f"{prefix}/{alias}": float(row[key]) for key, alias in names.items() if row.get(key)}


def payloads(training, validation, final):
    events = {}
    for row in training:
        step = int(row["step"])
        events[step] = {
            "train/real_interactions": step,
            **_numeric(
                row,
                {
                    "episode_return": "episode_return",
                    "episode_cost": "episode_cost",
                    "cumulative_training_cost": "cumulative_safety_cost",
                    "success_rate": "success_rate",
                    "physical_failure_rate": "physical_failure_rate",
                    "abort_rate": "abort_rate",
                    "gradient_updates": "gradient_updates",
                    "offline_samples": "offline_samples",
                    "model_transitions": "model_transitions",
                    "evaluation_interactions": "validation_interactions",
                    "probes": "diagnostic_interactions",
                },
                "train",
            ),
            **_numeric(row, {"training_seconds": "training_wall_time"}, "system"),
        }
    for row in validation:
        step = int(row["step"])
        events[step].update(_numeric(row, EVAL_NAMES, f"validation/{row['scenario']}"))
    for row in final:
        step = int(row["budget"])
        condition = row["condition"]
        events[step].update(_numeric(row, EVAL_NAMES, f"eval/{condition}"))
        events[step].update(_numeric(row, INFERENCE_NAMES, f"inference/{condition}"))
        events[step].update(
            _numeric(row, {"mean_inference_ms": "inference_latency_ms"}, f"system/{condition}")
        )
        events[step].update(
            _numeric(
                row,
                {
                    "parameter_count": "parameter_count",
                    "interactions_per_second": "interactions_per_second",
                },
                "system",
            )
        )
    return sorted(events.items())


def export_run(run_dir, final_dir, tracking_dir, mode, sdk=None):
    run_dir, final_dir, tracking_dir = map(Path, (run_dir, final_dir, tracking_dir))
    metadata = json.loads((run_dir / "metadata.json").read_text())
    status_path = run_dir / "wandb_export.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    if (
        mode == "disabled"
        or status.get("status") == "synced"
        or (mode == "offline" and status.get("status") == "offline")
    ):
        return status or {"status": "disabled"}
    tracking_dir.mkdir(parents=True, exist_ok=True)
    run_id = metadata["run_id"]
    status = {"id": run_id, "status": "pending", "mode": mode}
    write_json(status_path, status)
    try:
        if sdk is None:
            import wandb as sdk
        from omegaconf import OmegaConf

        resolved = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml"), resolve=True)
        # Allowlisted ECS study fields are code-controlled. Never read auth variables into config.
        config = {
            key: metadata[key]
            for key in (
                "method",
                "seed",
                "algorithm_version",
                "environment_version",
                "git_commit",
                "configuration_hash",
                "protocol_hash",
                "parameter_count",
                "hardware",
                "dependencies",
            )
            if key in metadata
        }
        config["network"] = resolved["network"]
        config["method_config"] = next(
            item["kwargs"]
            for item in resolved["algorithms"]
            if (item["label"] or item["name"]) == metadata["method"]
        )
        config["budget"] = resolved["training"]["steps"]
        config["permitted_training_masks"] = list(range(7))
        config["test_conditions"] = ["seen", "additive_abc", "positive_abc", "negative_abc"]
        run = sdk.init(
            id=run_id,
            resume="allow" if mode == "online" else None,
            mode=mode,
            project=os.getenv("WANDB_PROJECT", "ecs-rl-compositional-safety"),
            entity=os.getenv("WANDB_ENTITY"),
            dir=str(tracking_dir),
            name=f"{metadata['method']}-gridworld-seed{metadata['seed']}",
            group="ecs-rl-gridworld-development-v1",
            tags=[
                "ecs-rl",
                "compositional-safety",
                "gridworld",
                "development",
                "zero-shot",
                metadata["method"],
                f"seed-{metadata['seed']}",
            ],
            config=config,
            settings=sdk.Settings(
                init_timeout=15, disable_git=True, save_code=False, console="off"
            ),
        )
        try:
            run.define_metric("train/real_interactions")
            for prefix in ("train", "eval", "inference", "validation", "system"):
                run.define_metric(f"{prefix}/*", step_metric="train/real_interactions")
            for step, values in payloads(
                read_csv(run_dir / "train_metrics.csv"),
                read_csv(run_dir / "eval_metrics.csv"),
                read_csv(final_dir / "final_metrics.csv"),
            ):
                if step >= run.step:
                    run.log(values, step=step)
            url = run.url if mode == "online" else None
        finally:
            run.finish()
        status.update(status="synced" if mode == "online" else "offline", url=url)
    except Exception as error:
        # Do not serialize upstream exception messages that could contain auth material.
        status.update(status="failed", error_type=type(error).__name__)
    write_json(status_path, status)
    return status


def export_study(root, mode):
    root = Path(root).resolve()
    selection = json.loads((root / "final_manifest.json").read_text())
    statuses = []
    for directory in selection["evaluations"]:
        final = Path(directory)
        run_dir = next((root / "runs").glob(f"*/*/{final.parent.name}/{final.name}"))
        status = export_run(run_dir, final, root / "tracking", mode)
        if mode == "online" and status.get("status") == "failed":
            status = export_run(run_dir, final, root / "tracking", "offline")
        statuses.append({"method": final.parent.name, "run": final.name, **status})
    write_json(root / "wandb_status.json", statuses)
    return statuses


def export_report(root, mode):
    import wandb

    root = Path(root).resolve()
    destination = root / "wandb_report_status.json"
    if mode == "disabled" or destination.is_file():
        return
    project = os.getenv("WANDB_PROJECT", "ecs-rl-compositional-safety")
    available = {
        "main",
        "inference",
        "efficiency",
        "individual_seeds",
        "run_manifest",
        "paired_return_differences",
        "seen_by_configuration",
    }
    status = {"mode": mode, "status": "pending"}
    try:
        with wandb.init(
            project=project,
            entity=os.getenv("WANDB_ENTITY"),
            mode=mode,
            group="ecs-rl-gridworld-development-v1",
            job_type="comparison",
            name="gridworld-development-comparison",
            dir=str(root / "tracking"),
            settings=wandb.Settings(
                init_timeout=15, disable_git=True, save_code=False, console="off"
            ),
        ) as run:
            artifact = wandb.Artifact("gridworld-development-results", type="evaluation")
            for path in (root / "report").iterdir():
                if (path.suffix in {".csv", ".md"} and path.stem in available | {"REPORT"}) or (
                    path.suffix in {".pdf", ".png"} and path.name[:2].isdigit()
                ):
                    artifact.add_file(str(path), name=path.name)
            artifact.add_file(str(root / "test_manifest.json"), name="test_manifest.json")
            artifact.add_file(str(root / "final_manifest.json"), name="final_manifest.json")
            sample_run = next((root / "runs").glob("*/*/ecs_rl/*/config.yaml"))
            artifact.add_file(str(sample_run), name="resolved_protocol.yaml")
            run.log_artifact(artifact)
            status.update(
                status="synced" if mode == "online" else "offline",
                url=run.url if mode == "online" else None,
            )
    except Exception as error:
        status.update(status="failed", error_type=type(error).__name__)
    write_json(destination, status)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument(
        "--mode",
        choices=["disabled", "offline", "online"],
        default=os.getenv("WANDB_MODE", "offline"),
    )
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    statuses = export_study(args.root, args.mode)
    if args.report:
        export_report(args.root, args.mode)
    print(
        {
            status: sum(row["status"] == status for row in statuses)
            for status in sorted({row["status"] for row in statuses})
        }
    )
