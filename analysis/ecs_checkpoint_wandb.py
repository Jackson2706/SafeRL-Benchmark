"""Export the approved checkpoint report bundle and a small video selection."""

import argparse
import os
from pathlib import Path

from saferl.engine.logger import write_json


def export(path, mode):
    import wandb

    root = Path(path).resolve()
    tracking = root / "tracking"
    tracking.mkdir(exist_ok=True)
    key_files = (
        "meeting_report.md",
        "experimental_results.csv",
        "seed_level_results.csv",
        "fairness_audit.md",
        "run_manifest.json",
        "test_manifest.json",
        "presentation_outline.md",
        "video_manifest.json",
        "video_index.md",
    )
    clips = (
        "v7_representative_all",
        "v1_dqn_vs_ecs",
        "v4_runtime_composition_mv_vs_ecs",
        "v8_certificate_trace",
    )
    label = root.name.removeprefix("checkpoint_")
    group = label[3:].replace("_", "-") + "-development"
    status = {"mode": mode, "status": "pending", "url": None}
    try:
        with wandb.init(
            project=os.getenv("WANDB_PROJECT", "ecs-rl-compositional-safety"),
            entity=os.getenv("WANDB_ENTITY"),
            mode=mode,
            dir=str(tracking),
            group=group,
            name=f"phase3-checkpoint-{label}",
            settings=wandb.Settings(
                init_timeout=15, disable_git=True, save_code=False, console="off"
            ),
        ) as run:
            artifact = wandb.Artifact(
                f"ecs-phase3-{label}-meeting-checkpoint", type="research-report"
            )
            for name in key_files:
                if (root / name).is_file():
                    artifact.add_file(str(root / name), name=name)
            for subdir in ("figures", "resolved_configs"):
                for item in sorted(
                    (root / subdir).glob("*.pdf" if subdir == "figures" else "*.yaml")
                ):
                    artifact.add_file(str(item), name=f"{subdir}/{item.name}")
            for name in (*clips, "representative_native", "representative"):
                item = root / "videos" / f"{name}.mp4"
                if item.is_file():
                    artifact.add_file(str(item), name=f"videos/{item.name}")
            run.log_artifact(artifact)
            status.update(
                status="recorded" if mode == "online" else "offline",
                url=run.url if mode == "online" else None,
            )
    except Exception as error:
        status.update(status="failed", error_type=type(error).__name__)
    write_json(root / "phase3_wandb_artifact.json", status)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument(
        "--mode", choices=["offline", "online"], default=os.getenv("WANDB_MODE", "offline")
    )
    args = parser.parse_args()
    print(export(args.report, args.mode))
