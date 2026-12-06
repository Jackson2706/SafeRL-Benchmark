"""Maintain atomic meeting and cross-environment progress indexes."""

import argparse
import json
from pathlib import Path

from saferl.engine.logger import write_json

FOLDERS = {
    "gridworld": "checkpoint_01_gridworld",
    "darkroom": "checkpoint_02_darkroom",
    "point": "checkpoint_03_safety_point",
    "car": "checkpoint_04_safety_car",
    "halfcheetah": "checkpoint_05_halfcheetah",
}


def _atomic(path, text):
    pending = path.with_suffix(".tmp")
    pending.write_text(text)
    pending.replace(path)


def update(root):
    root = Path(root)
    reports = root / "reports"
    progress = {}
    for path in sorted(root.glob("*progress.json"), key=lambda path: path.stat().st_mtime):
        progress.update(json.loads(path.read_text()))
    folders = dict(FOLDERS)
    for name in ("point", "car", "halfcheetah"):
        extension = f"{folders[name]}_50k"
        if (reports / extension / "meeting_report.md").exists():
            folders[name] = extension
    rows = [
        "# Phase III status",
        "",
        "| Environment | Quantitative status | Videos |",
        "|---|---|---|",
    ]
    completed = [
        "# Available cross-environment results",
        "",
        "The comparison sets and common budgets differ by environment. Interpret each table on its own reward and safety scales.",
        "",
    ]
    checkpoint_links = ["# Available checkpoints", ""]
    for name, folder in folders.items():
        directory = reports / folder
        report = directory / "meeting_report.md"
        method_status = progress.get(name, {})
        video = "Available" if (directory / "video_manifest.json").exists() else "Pending"
        if report.exists():
            if name == "gridworld":
                status = "Six methods × three seeds, 50k each"
            else:
                manifest = directory / "run_manifest.json"
                budget = json.loads(manifest.read_text())["budget"] if manifest.exists() else None
                status = (
                    f"Two compatible controls × three seeds, {budget:,} each"
                    if budget
                    else "Control comparison available"
                )
            checkpoint_links.append(f"- [{name} meeting report]({folder}/meeting_report.md)")
            completed.append(
                f"- **{name}** · {status} · [Per-environment report](../{folder}/meeting_report.md)"
            )
        else:
            status = method_status.get("status", "Queued")
            if "target" in method_status:
                status += f" toward {method_status['target']:,}"
        rows.append(f"| {name} | {status} | {video} |")
    rows += [
        "",
        "ECS-RL simulator comparisons require a justified safety envelope and evidence applicability for productive actions. Runtime Composition requires domain-specific, validated primitive and proposition semantics. Unsupported cases have no performance rows.",
        "",
        "The original GridWorld checkpoint is the six-method study. The maze pilot is a distinct, versioned feasibility test.",
    ]
    completed += [
        "",
        "No raw returns are averaged across environments. The simulator safety event is any positive upstream cost in the episode. HalfCheetah task success is undefined under this protocol. These preliminary results use three independent training seeds.",
        "",
        "GridWorld’s prior-only controller reproduces the ECS-RL ABC return. The observed held-out return cannot be attributed to learned compositional decisions from that return alone. Assay comparisons are limited to one calibrated stationary measurement in the fixture. Physics rollouts do not acquire evidence from evaluator-only observations.",
    ]
    _atomic(reports / "PROGRESS.md", "\n".join(rows) + "\n")
    _atomic(reports / "LATEST_CHECKPOINT.md", "\n".join(checkpoint_links) + "\n")
    final = reports / "final_multi_environment"
    final.mkdir(exist_ok=True)
    _atomic(final / "partial_report.md", "\n".join(completed) + "\n")
    import pandas as pd

    tables = []
    for name, folder in folders.items():
        result = reports / folder / "experimental_results.csv"
        if result.exists():
            table = pd.read_csv(result)
            levels = reports / folder / "seed_level_results.csv"
            seeds = pd.read_csv(levels)
            field = "budget" if "budget" in seeds else "step"
            tables.append(
                table.assign(environment=name, training_decisions=int(seeds[field].max()))
            )
    if tables:
        pending = final / "environment_comparisons.tmp"
        pd.concat(tables, ignore_index=True).to_csv(pending, index=False, na_rep="N/A")
        pending.replace(final / "environment_comparisons.csv")
    write_json(
        reports / "progress_manifest.json",
        {
            name: progress.get(name, {})
            | {
                "report": folder,
                "report_available": (reports / folder / "meeting_report.md").is_file(),
                "video_available": (reports / folder / "video_manifest.json").is_file(),
            }
            for name, folder in folders.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    update(parser.parse_args().root)
