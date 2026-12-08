"""Build five-policy-seed environment checkpoints from research scheduler receipts."""

import csv
import json
from pathlib import Path

import pandas as pd

from saferl.analysis.ecs_development import seed_statistics
from saferl.core.ecs_applicability import na_rows
from saferl.engine.logger import write_json


def report(root, domain, jobs):
    selected = {
        key: job
        for key, job in jobs.items()
        if job["environment"] == domain and job["status"] not in {"BLOCKED", "UNSUPPORTED"}
    }
    main = {key: job for key, job in selected.items() if job["phase"] == "main"}
    if not main or any(job.get("upload_status") != "verified" for job in main.values()):
        return
    path = root / "reports" / domain
    path.mkdir(parents=True, exist_ok=True)
    online = {key: job for key, job in selected.items() if job.get("upload_status") == "verified"}
    values = []
    for job in online.values():
        folder = Path(job["evaluation"])
        limit = "final_metrics.csv" if domain == "gridworld" else "metrics.csv"
        values.append(pd.read_csv(folder / limit).assign(phase=job["phase"]))
    data = pd.concat(values, ignore_index=True)
    metrics = [
        "mean_return",
        "mean_success",
        "mean_collision",
        "mean_aborted",
        "mean_cost",
        "mean_violation",
        "worst_cost",
        "risk_bound_coverage",
        "mean_interval_width",
        "false_certification_rate",
    ]
    counts = data.groupby(["method", "condition"]).seed.nunique()
    verified = counts[counts == 5].index
    complete = (
        data.set_index(["method", "condition"])
        .loc[lambda frame: frame.index.isin(verified)]
        .reset_index()
    )
    identity = [job["wandb_id"] for job in online.values()]
    receipt = path / "upload.json"
    if receipt.exists() and json.loads(receipt.read_text()).get("runs") == identity:
        return
    complete.to_csv(path / "seed_results.csv", index=False)
    summary = seed_statistics(complete, metrics)
    unavailable = na_rows(domain)
    if unavailable:
        summary = pd.concat([summary, pd.DataFrame(unavailable)], ignore_index=True)
    summary.to_csv(path / "summary.csv", index=False)
    curves = []
    for job in online.values():
        run = Path(job["run"])
        curves.append(
            pd.read_csv(run / "train_metrics.csv").assign(method=job["algorithm"], seed=job["seed"])
        )
    training = pd.concat(curves, ignore_index=True)
    training.to_csv(path / "training.csv", index=False)
    from saferl.analysis.ecs_simulator_report import _curves
    from saferl.analysis.ecs_development import COLORS, LABELS, comparison_label

    for name in complete.method.unique():
        LABELS.setdefault(name, comparison_label(name))
        COLORS.setdefault(name, f"C{list(complete.method.unique()).index(name) % 10}")
    training = training[training.method.isin(complete.method)]
    _curves(
        training,
        {
            "episode_return": "Training return",
            "cumulative_training_cost": "Counted training safety cost",
        },
        path,
    )
    write_json(path / "runs.json", online)
    lines = [
        f"# Research checkpoint for {domain}",
        "",
        "All displayed method-condition aggregates use five independent policy seeds and 300 test episodes per policy and condition.",
        "",
        "[Seed-level rows](seed_results.csv) · [Aggregate rows](summary.csv) · [Provenance](runs.json)",
        "",
        "This checkpoint reports the measured finite-action comparison. Blocked methods remain in the master manifest.",
    ]
    if domain == "gridworld":
        lines.append(
            "The protected-route confounder remains. This corridor is a mechanism reference."
        )
    if domain == "darkroom":
        lines.extend(
            [
                "",
                "| Method | Condition | Mean cost | Violation rate | Worst cost | Mean return | Abort rate | Success rate |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for (method, condition), rows in complete.groupby(["method", "condition"]):
            lines.append(
                f"| {comparison_label(method)} | {condition} | {rows.mean_cost.mean():.4f} "
                f"| {rows.mean_violation.mean():.2%} | {rows.worst_cost.max():.4f} "
                f"| {rows.mean_return.mean():.4f} | {rows.mean_aborted.mean():.2%} "
                f"| {rows.mean_success.mean():.2%} |"
            )
    if unavailable:
        lines.extend(["", "| Method | Applicability | Reason |", "|---|---|---|"])
        lines.extend(f"| {row['method']} | N/A | {row['reason']} |" for row in unavailable)
    (path / "report.md").write_text("\n".join(lines) + "\n")

    if domain != "gridworld":
        from saferl.analysis.ecs_simulator_video import record

        if not (path / "final").exists():
            (path / "final").symlink_to(root / "evaluations" / domain, target_is_directory=True)
        try:
            record(path, seed=51000)
        except Exception as error:
            write_json(path / "video_issue.json", {"error_type": type(error).__name__})
    else:
        from saferl.analysis.ecs_video import render_clip

        panels = []
        for job in main.values():
            if job["seed"] != 0:
                continue
            source = Path(job["evaluation"])
            rows = [
                row
                for line in (source / "decisions.jsonl").read_text().splitlines()
                if (row := json.loads(line))["seed"] == 51000 and row["condition"] == "positive_abc"
            ]
            with (source / "final_episodes.csv").open() as stream:
                outcome = next(
                    row
                    for row in csv.DictReader(stream)
                    if row["evaluation_seed"] == "51000" and row["condition"] == "positive_abc"
                )
            for key in ("return", "cost"):
                outcome[key] = float(outcome[key])
            for key in ("success", "collision", "length"):
                outcome[key] = int(outcome[key])
            outcome["aborted"] = outcome["aborted"] == "True"
            panels.append((job["algorithm"], rows, outcome))
        render_clip(
            path / "representative.mp4",
            panels,
            "GridWorld research reference · positive ABC · fixed seed 0 / 51000",
        )
        write_json(
            path / "video_manifest.json",
            {
                "file": "representative.mp4",
                "training_seed": 0,
                "evaluation_seed": 51000,
                "method_sources": {
                    job["algorithm"]: job["evaluation"] for job in main.values() if job["seed"] == 0
                },
            },
        )
    import wandb

    campaign = next(iter(main.values())).get("campaign", "research-v1")
    with wandb.init(
        entity="jackson2706",
        project="SafetyRL",
        mode="online",
        name=f"{domain} {campaign} environment checkpoint",
        group=f"{campaign}/{domain}/report",
        dir=str(root),
    ) as tracked:
        bundle = wandb.Artifact(f"ecs-{campaign}-{domain}-checkpoint", type="research-report")
        for file in path.iterdir():
            if file.is_file() and file.suffix in {".csv", ".json", ".md", ".pdf", ".png", ".mp4"}:
                bundle.add_file(str(file), name=file.name)
        video_dir = path / "videos"
        if video_dir.is_dir():
            bundle.add_dir(str(video_dir), name="videos")
        uploaded = tracked.log_artifact(bundle)
        uploaded.wait(timeout=180)
        checked = wandb.Api(timeout=15).artifact(
            f"{tracked.entity}/{tracked.project}/{uploaded.name}"
        )
        url = tracked.url
    write_json(receipt, {"artifact": checked.name, "url": url, "runs": identity})
    for key, job in online.items():
        if (job["algorithm"], "seen" if domain == "gridworld" else "id") in verified:
            video = (path / "video_manifest.json").is_file()
            record = root / "status" / f"{key}.json"
            previous = json.loads(record.read_text())
            write_json(
                record,
                previous
                | {
                    "status": "COMPLETED" if video else "UPLOADED",
                    "report_status": "verified",
                    "report_url": url,
                    "video_status": "verified" if video else "BLOCKED",
                },
            )
