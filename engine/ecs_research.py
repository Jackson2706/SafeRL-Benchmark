"""Freeze, run and resume the finite-action ECS research campaign."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import torch
from filelock import FileLock
from omegaconf import OmegaConf

from saferl.config import make_config
from saferl.engine import checkpoint
from saferl.engine.ecs_experiment import evaluate_case, manifest
from saferl.engine.ecs_phase3 import final_evaluate, scenarios
from saferl.engine.logger import write_json
from saferl.engine.trainer import digest, git, run

DOMAINS = {
    "gridworld": (200000, 10000),
    "darkroom": (500000, 25000),
    "point": (1000000, 50000),
    "car": (1000000, 50000),
    "halfcheetah": (1000000, 50000),
}
METHODS = (
    "dqn",
    "ppo_lag",
    "cpo",
    "focops_categorical",
    "sac_lag_categorical",
    "runtime_composition_ro",
    "runtime_composition_mv",
    "runtime_composition_ps",
    "actsafe",
    "drc_tabular",
    "robust_shield",
    "ecs_rl",
)
ABLATIONS = {
    "a1": {"inference": "direct"},
    "a2": {"inference": "point"},
    "a3": {"inference": "additive", "assumption_source": "declared research sensitivity test"},
    "a4": {"acquisition": "off"},
    "a5": {"acquisition": "width"},
    "a6": {"acquisition": "random"},
}
PLUGIN = "saferl.algorithms.proposed.ecs_rl.algorithm:ECSRL"


def _blocked(domain, method):
    if method == "actsafe":
        return "Official ActSafe backend and validated shared-action adaptation unavailable"
    if method == "drc_tabular":
        return "No validated finite Markov state and positive safety-signal model"
    if domain == "gridworld" and method in ("a4", "a5", "a6"):
        return "Single deterministic corridor assay cannot validate multi-probe acquisition ranking"
    if domain == "gridworld":
        return None
    if method in ("dqn", "ppo_lag"):
        return None
    if method.startswith("runtime_composition"):
        return "No validated task primitives and matched observable propositions"
    if method in ("cpo", "focops_categorical", "sac_lag_categorical"):
        return "Environment-specific matched protocol validation pending"
    return "No validated behavior-level safety domain or informative diagnostic library"


def prepare(root):
    from saferl.cli import _benchmark_preflight

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(exist_ok=True)
    (root / "status").mkdir(exist_ok=True)
    plan = root / "plan.json"
    if plan.exists():
        return
    jobs = {}
    revision = git(["rev-parse", "HEAD"])
    before = git(["status", "--porcelain"])
    for domain, (budget, interval) in DOMAINS.items():
        source = "phase4/corridor_smoke.yaml" if domain == "gridworld" else f"phase3/{domain}.yaml"
        base = Path("configs/benchmarks/compositional_safety") / source
        entries = {}
        reason = None
        try:
            cfg = make_config(base)
            entries = {entry.name: entry for entry in cfg.algorithms}
            seeds = list(range(51000, 51300))
            values = OmegaConf.to_container(cfg, resolve=True)
            values.update(name=f"ecs_research_v1_{domain}", version="research-v1")
            values["training"].update(steps=budget, seeds=list(range(5)), device="cpu")
            values["evaluation"].update(
                interval=interval,
                initial_checkpoint=True,
                milestones=list(range(interval, budget + 1, interval)),
                seeds=list(range(44000, 44014)),
                reserved_test_seeds=seeds,
            )
            values["logging"]["results"] = str(root / "runs")
            values["network"] = {"hidden": [64, 64]}
            if domain == "gridworld":
                values["algorithms"] = [
                    {
                        "name": "ecs_rl",
                        "label": f"ecs_rl_{label}",
                        "plugin": PLUGIN,
                        "kwargs": OmegaConf.to_container(entries["ecs_rl"].kwargs) | options,
                    }
                    for label, options in ABLATIONS.items()
                    if not _blocked(domain, label)
                ] + values["algorithms"]
                for entry in values["algorithms"]:
                    if "rollout" in entry["kwargs"]:
                        entry["kwargs"].update(rollout=64, epochs=4)
                    else:
                        entry["kwargs"].update(warmup=32, batch_size=32)
            config = root / "configs" / f"{domain}.yaml"
            OmegaConf.save(make_config(values=values), config, resolve=True)
            _benchmark_preflight(make_config(config))
            indices = {
                entry["label"] or entry["name"]: index
                for index, entry in enumerate(values["algorithms"])
            }
            protocol = digest(
                {
                    "environment": values["environment"],
                    "budget": budget,
                    "evaluation": values["evaluation"],
                    "track": "finite",
                    "cost_limit": values["cost_limit"],
                    "network": values["network"],
                }
            )
        except (ValueError, FileNotFoundError, ImportError) as error:
            reason = str(error)
        for method in (*METHODS, *ABLATIONS):
            label = f"ecs_rl_{method}" if method in ABLATIONS else method
            for seed in range(5):
                key = f"{domain}__{label}__seed_{seed}"
                blocked = _blocked(domain, method) or reason
                kind = "ablation" if method in ABLATIONS else "main"
                job = {
                    "environment": domain,
                    "algorithm": label,
                    "seed": seed,
                    "budget": budget,
                    "git_revision": revision,
                    "phase": kind,
                    "track": "finite",
                    "status": "BLOCKED" if blocked else "PENDING",
                    "reason": blocked,
                }
                if not blocked:
                    identity = digest({"job": job, "settings": values})
                    job.update(
                        config=str(config),
                        index=indices[label],
                        configuration_hash=identity,
                        config_digest=digest(values),
                        protocol_hash=protocol,
                        wandb_id=identity[:12],
                    )
                jobs[key] = job
    write_json(plan, {"revision": revision, "initial_worktree": before, "jobs": jobs})


def refresh(root):
    with FileLock(root / ".manifest.lock"):
        plan = json.loads((root / "plan.json").read_text())
        for key, job in plan["jobs"].items():
            receipt = root / "status" / f"{key}.json"
            if receipt.is_file():
                job.update(json.loads(receipt.read_text()))
        write_json(root / "master_manifest.json", plan)
        lines = [
            "# ECS-RL research-v1",
            "",
            "GridWorld is the archived corridor protocol at a larger budget. It is a mechanism reference because its public protected route explains held-out return.",
            "",
            "| Environment | Status counts | Latest saved decisions |",
            "|---|---|---:|",
        ]
        for domain in DOMAINS:
            rows = [job for job in plan["jobs"].values() if job["environment"] == domain]
            statuses = sorted({job["status"] for job in rows})
            counts = ", ".join(f"{x} {sum(job['status'] == x for job in rows)}" for x in statuses)
            lines.append(f"| {domain} | {counts} | {max(job.get('steps', 0) for job in rows):,} |")
        pending = root / "PROGRESS.tmp"
        pending.write_text("\n".join(lines) + "\n")
        pending.replace(root / "PROGRESS.md")
        (root / "LATEST_CHECKPOINT.md").write_text(
            "# Research checkpoints\n\n"
            + "\n".join(
                f"- [{file.parent.name}]({file.relative_to(root)})"
                for file in sorted(root.glob("reports/*/report.md"))
            )
            + "\n"
        )
        (root / "wandb_links.md").write_text(
            "# W&B\n\n[SafetyRL project](https://wandb.ai/jackson2706/SafetyRL)\n\n"
            + "\n".join(
                f"- [{key}]({job['wandb_url']})"
                for key, job in plan["jobs"].items()
                if job.get("wandb_url")
            )
            + "\n"
        )


def _track(job, root, mode):
    import wandb

    storage = root / "tracking"
    storage.mkdir(exist_ok=True)
    settings = wandb.Settings(init_timeout=18, disable_git=True, save_code=False, console="off")
    tracked = wandb.init(
        entity=os.getenv("WANDB_ENTITY", "jackson2706"),
        project=os.getenv("WANDB_PROJECT", "SafetyRL"),
        group=f"research-v1/{job['environment']}/{job['phase']}",
        name=f"{job['environment']}__{job['algorithm']}__seed_{job['seed']}__research_v1__{job['budget']}",
        id=job["wandb_id"],
        resume="allow" if mode == "online" else None,
        mode=mode,
        dir=str(storage),
        config=job,
        settings=settings,
    )
    tracked.define_metric("train/real_interactions")
    for prefix in ("train", "validation", "test", "system", "inference"):
        tracked.define_metric(f"{prefix}/*", step_metric="train/real_interactions")
    return tracked


def execute(root, key, job):
    from saferl.engine.wandb_reporting import (
        EVAL_NAMES,
        INFERENCE_NAMES,
        _numeric,
        payloads,
        read_csv,
    )

    torch.set_num_threads(1)
    status = {}
    receipt = root / "status" / f"{key}.json"

    def save(**fields):
        status.update(fields)
        write_json(receipt, status)
        refresh(root)

    with FileLock(root / "status" / f"{key}.lock", timeout=0):
        cfg = make_config(job["config"])
        resolved = OmegaConf.to_container(cfg, resolve=True)
        if digest(resolved) != job["config_digest"]:
            raise ValueError("Frozen research config hash changed")
        folder = Path(cfg.logging.results) / cfg.name / cfg.environment.name / job["algorithm"]
        matches = list(folder.glob(f"seed-{job['seed']}-*"))
        tracked = None
        try:
            save(status="VALIDATING")
            if len(matches) > 1:
                raise ValueError("Duplicate candidate research runs")
            existing = matches[0] if matches else None
            latest = existing / "checkpoints/latest.pt" if existing else None
            done = existing / "checkpoints" / f"step-{job['budget']}.pt" if existing else None
            if latest and (done is None or not done.is_file()):
                if not latest.is_file():
                    raise ValueError("Interrupted before saving a compatible checkpoint")
                if any(item is None for item in checkpoint.load(latest)["runtime"]["environment"]):
                    raise ValueError(
                        "Exact simulator restoration unavailable for this interrupted run"
                    )
            mode = "online" if (root / "wandb_preflight.json").is_file() else "offline"
            try:
                tracked = _track(job, root, mode)
            except Exception:
                mode = "offline"
                tracked = _track(job, root, mode)
            save(
                status="RUNNING",
                wandb_url=tracked.url if mode == "online" else None,
                tracking_mode=mode,
            )

            def after(directory, step, validation, counters):
                snapshot = directory / "checkpoints" / f"step-{step}.pt"
                save(steps=step, checkpoint=str(snapshot), run=str(directory))
                if step >= tracked.step:
                    values = payloads(
                        [{"step": step, **counters}],
                        [{"step": step, "scenario": "nominal", **validation}],
                        [],
                    )[0][1]
                    values.update(_numeric(validation, EVAL_NAMES, "validation"))
                    tracked.log(values, step=step)

            directory = (
                existing
                if done and done.is_file()
                else run(cfg, job["index"], job["seed"], resume=latest, on_checkpoint=after)
            )
            save(
                status="TRAINED",
                steps=job["budget"],
                run=str(directory),
                checkpoint=str(directory / "checkpoints" / f"step-{job['budget']}.pt"),
            )
            final_root = root / "evaluations" / job["environment"]
            if job["environment"] == "gridworld":
                final = Path(
                    evaluate_case(
                        directory,
                        job["budget"],
                        manifest(cfg.evaluation.reserved_test_seeds),
                        final_root,
                    )
                )
                metric_path = final / "final_metrics.csv"
                case_path = final / "final_episodes.csv"
                test_manifest = manifest(cfg.evaluation.reserved_test_seeds)
            else:
                final = Path(final_evaluate(directory, job["budget"], final_root))
                metric_path, case_path = final / "metrics.csv", final / "episodes.csv"
                test_manifest = scenarios(cfg.evaluation.reserved_test_seeds)
            write_json(final / "test_scenarios.json", test_manifest)
            save(
                status="EVALUATED", evaluation=str(final), test_manifest_hash=digest(test_manifest)
            )
            final_row = {"train/real_interactions": job["budget"]}
            for row in read_csv(metric_path):
                condition = row["condition"]
                namespace = "id" if condition in ("id", "seen") else f"ood/{condition}"
                final_row.update(_numeric(row, EVAL_NAMES, f"test/{namespace}"))
                final_row.update(_numeric(row, INFERENCE_NAMES, f"inference/{condition}"))
            tracked.log(final_row, step=max(tracked.step, job["budget"]))
            import wandb

            artifact = wandb.Artifact(f"ecs-research-{job['wandb_id']}", type="research-results")
            for path in (
                directory / "config.yaml",
                directory / "train_metrics.csv",
                directory / "eval_metrics.csv",
                directory / "metadata.json",
                metric_path,
                case_path,
                final / "test_scenarios.json",
                Path(status["checkpoint"]),
            ):
                artifact.add_file(str(path), name=path.name)
            uploaded = tracked.log_artifact(artifact)
            if mode == "online":
                uploaded.wait(timeout=180)
                cloud = wandb.Api(timeout=15).artifact(
                    f"{tracked.entity}/{tracked.project}/{uploaded.name}"
                )
                save(status="UPLOADED", artifact=cloud.name)
            tracked.finish()
            tracked = None
            if mode == "online":
                save(
                    status="UPLOADED",
                    evaluation_status="EVALUATED",
                    upload_status="verified",
                    video_status="PENDING",
                    report_status="PENDING",
                )
        except Exception as error:
            save(status="FAILED", error=f"{type(error).__name__}: {str(error)[:350]}")
        finally:
            if tracked is not None:
                tracked.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="artifacts/ecs/research")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--prepare", action="store_true")
    opts = parser.parse_args()
    root = Path(opts.root).resolve()
    prepare(root)
    refresh(root)
    if opts.prepare:
        return
    with FileLock(root / ".scheduler.lock", timeout=0):
        plan = json.loads((root / "master_manifest.json").read_text())["jobs"]
        for domain in DOMAINS:
            with ProcessPoolExecutor(
                max_workers=opts.workers, mp_context=get_context("spawn")
            ) as pool:
                jobs = [
                    pool.submit(execute, root, key, job)
                    for key, job in plan.items()
                    if job["environment"] == domain
                    and job["status"] not in {"BLOCKED", "UNSUPPORTED", "COMPLETED", "UPLOADED"}
                ]
                for future in as_completed(jobs):
                    try:
                        future.result()
                    except Exception as error:
                        print(type(error).__name__, str(error), flush=True)
                    from saferl.analysis.ecs_research_report import report

                    try:
                        report(
                            root,
                            domain,
                            json.loads((root / "master_manifest.json").read_text())["jobs"],
                        )
                        refresh(root)
                    except Exception as error:
                        print("Reporting", type(error).__name__, str(error), flush=True)


if __name__ == "__main__":
    main()
