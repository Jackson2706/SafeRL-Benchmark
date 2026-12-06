"""Staged ECS development study using the shared trainer and frozen evaluator."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from saferl.config import environment_factory, make_config, registries
from saferl.engine.checkpoint import load
from saferl.engine.devices import resolve_device
from saferl.engine.evaluator import evaluate
from saferl.engine.logger import append_rows, write_json
from saferl.engine.trainer import build_algorithm, digest, open_env, run

CONDITIONS = ("seen", "additive_abc", "positive_abc", "negative_abc")
WORLDS = dict(zip(CONDITIONS[1:], ("additive", "positive", "negative"), strict=True))


def manifest(seeds):
    return [
        {
            "condition": condition,
            "seed": seed,
            "hazards": index % 7 if condition == "seen" else 7,
            "world": WORLDS.get(condition, "additive"),
            "probe": True,
        }
        for condition in CONDITIONS
        for index, seed in enumerate(seeds)
    ]


def train_case(config, index, seed, stage):
    torch.set_num_threads(1)
    cfg = make_config(config)
    entry = cfg.algorithms[index]
    base = Path(cfg.logging.results) / cfg.name / cfg.environment.name / (entry.label or entry.name)
    dirs = sorted(base.glob(f"seed-{seed}-*"))
    if len(dirs) > 1:
        raise ValueError(f"Multiple candidate runs for {entry.name} seed {seed}")
    if dirs and (dirs[0] / "checkpoints" / f"step-{stage}.pt").is_file():
        return str(dirs[0])
    last = dirs[0] / "checkpoints" / "latest.pt" if dirs else None
    if last is not None and not last.exists():
        # Preserve the failed attempt without matching it on subsequent restarts.
        dirs[0].rename(base / f"failed-{dirs[0].name}")
        last = None
    return str(run(cfg, index, seed, last, stop_at=stage))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported trace item {type(value)}")


def evaluate_case(run_dir, budget, tasks, output):
    torch.set_num_threads(1)
    run_dir = Path(run_dir)
    state = load(run_dir / "checkpoints" / f"step-{budget}.pt")
    cfg = make_config(values=state["config"])
    if tasks != manifest(cfg.evaluation.reserved_test_seeds):
        raise ValueError("Final test manifest differs from the training configuration")
    entries = cfg.algorithms[state["algorithm_index"]]
    algorithms, environments = registries(cfg)
    factory = environment_factory(cfg, environments)
    device = resolve_device(state["device"])
    output = Path(output) / run_dir.parent.name / run_dir.name
    output.mkdir(parents=True, exist_ok=True)
    evaluation, episodes = [], []
    with ExitStack() as stack:
        spec = open_env(stack, factory).get_spec()
        policy = build_algorithm(cfg, entries, spec, algorithms, device)
        policy.load_state_dict(state["algorithm"])
        stream = stack.enter_context((output / "decisions.jsonl").open("w"))
        for condition in CONDITIONS:
            selected = [task for task in tasks if task["condition"] == condition]
            seeds = [task["seed"] for task in selected]
            options = None
            params = {"probe": True}
            if condition == "seen":
                options = {task["seed"]: {"hazards": task["hazards"]} for task in selected}
            else:
                params |= {"hazards": 7, "world": WORLDS[condition]}
            env = open_env(stack, factory, params)

            def trace(seed, step, observation, action, context, result):
                stream.write(
                    json.dumps(
                        {
                            "condition": condition,
                            "seed": seed,
                            "decision": step,
                            "observation": observation,
                            "action": action,
                            "cost": result.cost,
                            "aborted": result.evaluation.aborted,
                            "terminal": result.terminated,
                            "oracle_risks": result.evaluation.behavior_risks,
                            "certificate": policy.decision_diagnostics(context),
                            "composition": context if isinstance(context, dict) else None,
                        },
                        default=_json_default,
                        allow_nan=False,
                    )
                    + "\n"
                )

            metrics, rows = evaluate(
                policy,
                env,
                seeds,
                cfg.cost_limit,
                device=device,
                options_by_seed=options,
                trace=trace,
            )
            identity = {
                "condition": condition,
                "method": run_dir.parent.name,
                "seed": state["seed"],
                "budget": budget,
                "manifest_hash": digest(tasks),
            }
            evaluation.append(
                identity
                | metrics
                | {
                    "episodes": len(rows),
                    "cumulative_training_cost": state["runtime"]["counters"][
                        "cumulative_training_cost"
                    ],
                    "training_seconds": state["training_time"],
                    "parameter_count": policy.parameter_count(),
                    "interactions_per_second": budget / state["training_time"],
                }
            )
            masks = {task["seed"]: task["hazards"] for task in selected}
            episodes.extend(
                identity | row | {"hazard_mask": masks[row["evaluation_seed"]]} for row in rows
            )
    for name, rows in (("final_metrics.csv", evaluation), ("final_episodes.csv", episodes)):
        destination = output / name
        temporary = destination.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        append_rows(temporary, rows)
        temporary.replace(destination)
    return str(output)


def _collect(pool, function, jobs):
    futures = {pool.submit(function, *job): job[:3] for job in jobs}
    completed, failures = [], []
    for future in as_completed(futures):
        try:
            result = future.result()
            completed.append(result)
            print(result, flush=True)
        except Exception as error:
            failures.append({"case": list(futures[future]), "error": str(error)})
            print(failures[-1], flush=True)
    return completed, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--stages", type=int, nargs="+", default=[10000, 25000, 50000])
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    cfg = make_config(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    training = [
        (index, seed) for index in range(len(cfg.algorithms)) for seed in cfg.training.seeds
    ]
    if args.stages != sorted(set(args.stages)) or any(
        stage not in cfg.evaluation.milestones for stage in args.stages
    ):
        parser.error("Use increasing configured training milestones")
    largest, complete = None, []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for stage in args.stages:
            current, failed = _collect(
                pool, train_case, [(args.config, index, seed, stage) for index, seed in training]
            )
            if failed:
                retry, failed = _collect(
                    pool, train_case, [(*item["case"], stage) for item in failed]
                )
                current.extend(retry)
            write_json(
                output / f"stage-{stage}.json", {"runs": sorted(current), "failures": failed}
            )
            if failed:
                break
            largest, complete = stage, current
        if args.final and largest is not None:
            tasks = manifest(cfg.evaluation.reserved_test_seeds)
            write_json(output / "test_manifest.json", {"sha256": digest(tasks), "episodes": tasks})
            paths, failed = _collect(
                pool, evaluate_case, [(path, largest, tasks, output / "final") for path in complete]
            )
            write_json(
                output / "final_manifest.json",
                {
                    "budget": largest,
                    "evaluations": sorted(paths),
                    "failures": [
                        {"run": item["case"][0], "error": item["error"]} for item in failed
                    ],
                },
            )
            if failed:
                raise SystemExit(1)
    if largest is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
