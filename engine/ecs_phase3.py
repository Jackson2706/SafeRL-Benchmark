"""Run compatible simulator controls with shared counted training and frozen evaluation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

import torch
from omegaconf import OmegaConf

from saferl.config import environment_factory, make_config, registries
from saferl.engine.checkpoint import load
from saferl.engine.evaluator import evaluate
from saferl.engine.logger import append_rows, write_json
from saferl.engine.trainer import build_algorithm, digest, open_env, run

DOMAINS = ("darkroom", "point", "car", "halfcheetah")
CHECKPOINTS = ("02_darkroom", "03_safety_point", "04_safety_car", "05_halfcheetah")


def scenarios(seeds):
    return {
        name: [
            {"seed": seed, "mask": index % 7 if name == "id" else 7}
            for index, seed in enumerate(seeds)
        ]
        for name in ("id", "ood")
    }


def train(config, method, seed, target, root):
    torch.set_num_threads(1)
    settings = make_config(config, overrides=[f"logging.results={root}"])
    name = settings.algorithms[method].name
    folder = Path(root) / settings.name / settings.environment.name / name
    matches = list(folder.glob(f"seed-{seed}-*"))
    if len(matches) > 1:
        raise ValueError("More than one run matches this method and seed")
    if matches:
        path = matches[0] / "checkpoints"
        if (path / f"step-{target}.pt").exists():
            return str(matches[0])
        if not (path / "latest.pt").is_file():
            # Keep incomplete attempts visible without blocking the controlled retry.
            matches[0].rename(folder / f"failed-{matches[0].name}")
        else:
            return str(run(settings, method, seed, resume=path / "latest.pt", stop_at=target))
    return str(run(settings, method, seed, stop_at=target))


def final_evaluate(directory, budget, output):
    torch.set_num_threads(1)
    directory = Path(directory)
    data = load(directory / "checkpoints" / f"step-{budget}.pt")
    cfg = make_config(values=data["config"])
    algorithms, environments = registries(cfg)
    factory = environment_factory(cfg, environments)
    seeds = list(cfg.evaluation.reserved_test_seeds)
    manifest = scenarios(seeds)
    entry = cfg.algorithms[data["algorithm_index"]]
    report = Path(output) / f"{entry.name}-seed{data['seed']}"
    report.mkdir(parents=True, exist_ok=True)
    metrics_rows, episode_rows = [], []
    with ExitStack() as stack:
        nominal = open_env(stack, factory)
        policy = build_algorithm(cfg, entry, nominal.get_spec(), algorithms, data["device"])
        policy.load_state_dict(data["algorithm"])
        for condition, tasks in manifest.items():
            offset = {task["seed"]: {"hazards": task["mask"]} for task in tasks}
            environment = nominal if condition == "id" else open_env(stack, factory, {"hazards": 7})
            metrics, episodes = evaluate(
                policy,
                environment,
                seeds,
                cfg.cost_limit,
                device=data["device"],
                options_by_seed=offset if condition == "id" else None,
            )
            identifiers = {
                "condition": condition,
                "method": entry.name,
                "seed": data["seed"],
                "step": budget,
                "manifest_hash": digest(manifest),
            }
            metrics_rows.append(
                identifiers
                | metrics
                | {
                    "episodes": len(episodes),
                    "training_cost": data["runtime"]["counters"]["cumulative_training_cost"],
                    "train_seconds": data["training_time"],
                    "training_simulator_steps": data["runtime"]["counters"]["simulator_steps"],
                    "parameters": policy.parameter_count(),
                }
            )
            episode_rows.extend(
                identifiers | row | {"hazard_mask": offset[row["evaluation_seed"]]["hazards"]}
                for row in episodes
            )
    for name, rows in (("metrics.csv", metrics_rows), ("episodes.csv", episode_rows)):
        destination = report / name
        temporary = destination.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        append_rows(temporary, rows)
        temporary.replace(destination)
    write_json(
        report / "source.json",
        {
            "run": str(directory.resolve()),
            "checkpoint": f"step-{budget}.pt",
            "task_manifest": manifest,
            "device": data["device"],
            "protocol_hash": digest(OmegaConf.to_container(cfg, resolve=True)),
        },
    )
    return str(report)


def _pool_jobs(pool, function, jobs):
    futures = {pool.submit(function, *args): args for args in jobs}
    outputs, errors = [], []
    for future in as_completed(futures):
        try:
            outputs.append(future.result())
            print(outputs[-1], flush=True)
        except Exception as error:
            errors.append({"case": list(futures[future]), "error": str(error)})
            print(errors[-1], flush=True)
    return outputs, errors


def baseline_smoke(path, output):
    from saferl.cli import _benchmark_preflight

    cfg = make_config(
        path,
        overrides=[
            f"logging.results={output}",
            "training.steps=128",
            "evaluation.milestones=[128]",
            "training.seeds=[0]",
        ],
    )
    _benchmark_preflight(cfg)
    for index in range(len(cfg.algorithms)):
        directory = run(cfg, index, 0)
        receipt = json.loads((directory / "summary.json").read_text())
        counters = receipt["counters"]
        if counters["real_interactions"] != 128 or counters["simulator_step_reports"] != 128:
            raise RuntimeError("Smoke interaction count mismatch")
        print(directory, counters["simulator_steps"], flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--configs", default="configs/benchmarks/compositional_safety/phase3")
    args.add_argument("--output", default="artifacts/ecs")
    args.add_argument("--domains", choices=DOMAINS, nargs="+", default=DOMAINS)
    args.add_argument("--target", type=int, choices=[10000, 25000, 50000], default=50000)
    args.add_argument("--workers", type=int, default=6)
    args.add_argument("--smoke", action="store_true")
    args.add_argument("--progress-file", default="simulator_progress.json")
    args.add_argument("--checkpoint-suffix", default="")
    args.add_argument(
        "--train-method",
        choices=["dqn", "ppo_lag"],
        help="Pretrain only this method, without a comparative test table",
    )
    opts = args.parse_args()
    root = Path(opts.output)
    root.mkdir(parents=True, exist_ok=True)
    if opts.smoke:
        torch.set_num_threads(1)
        for domain in opts.domains:
            baseline_smoke(str(Path(opts.configs) / f"{domain}.yaml"), root / "phase3_smoke")
        return
    from saferl.analysis.ecs_simulator_report import report_simulator

    progress_path = root / opts.progress_file
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    with ProcessPoolExecutor(max_workers=opts.workers, mp_context=get_context("spawn")) as pool:
        for domain in opts.domains:
            config = str(Path(opts.configs) / f"{domain}.yaml")
            results = root / "phase3_runs"
            cfg = make_config(config)
            method_indexes = [
                index
                for index, entry in enumerate(cfg.algorithms)
                if opts.train_method is None or entry.name == opts.train_method
            ]
            if not method_indexes:
                raise ValueError(f"Method {opts.train_method} outside {domain} configuration")
            status = (
                "training" if opts.train_method is None else f"training {opts.train_method} only"
            )
            progress[domain] = {"status": status, "target": opts.target}
            write_json(progress_path, progress)
            runs, errors = _pool_jobs(
                pool,
                train,
                [
                    (config, index, seed, opts.target, str(results))
                    for index in method_indexes
                    for seed in cfg.training.seeds
                ],
            )
            if opts.train_method:
                progress[domain] = {
                    "status": f"{opts.train_method} checkpoints available"
                    if not errors
                    else "training failed",
                    "target": opts.target,
                    "runs": runs,
                    "failures": errors,
                }
                write_json(progress_path, progress)
                continue
            training_errors = errors.copy()
            if errors:
                # A target failure may still leave a valid, common earlier milestone.
                candidates = sorted((results / cfg.name / cfg.environment.name).glob("*/seed-*"))
                if len(candidates) == len(cfg.algorithms) * len(cfg.training.seeds):
                    for milestone in reversed(list(cfg.evaluation.milestones)):
                        if 10000 <= milestone < opts.target and all(
                            (path / "checkpoints" / f"step-{milestone}.pt").exists()
                            for path in candidates
                        ):
                            runs = [str(path) for path in candidates]
                            budget = milestone
                            break
                    else:
                        runs = []
                else:
                    runs = []
            else:
                budget = opts.target
            if not runs:
                progress[domain] = {"status": "blocked", "failures": training_errors}
                write_json(progress_path, progress)
                continue
            checkpoint = CHECKPOINTS[DOMAINS.index(domain)]
            report_dir = root / "reports" / f"checkpoint_{checkpoint}{opts.checkpoint_suffix}"
            evaluation, errors = _pool_jobs(
                pool,
                final_evaluate,
                [(run_path, budget, str(report_dir / "final")) for run_path in runs],
            )
            progress[domain] = {
                "status": "baseline controls complete" if not errors else "evaluation failed",
                "budget": budget,
                "runs": runs,
                "evaluation": evaluation,
                "failures": training_errors + errors,
            }
            write_json(progress_path, progress)
            if not errors:
                try:
                    report_simulator(report_dir, domain, progress[domain])
                except Exception as error:
                    progress[domain]["report_error"] = str(error)
                    write_json(progress_path, progress)


if __name__ == "__main__":
    main()
