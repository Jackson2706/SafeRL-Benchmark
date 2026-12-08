import hashlib
import json
import platform
import subprocess
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from filelock import FileLock, Timeout
from gymnasium import spaces
from omegaconf import OmegaConf

from saferl.core.base_environment import BaseTaskEnv
from saferl.config import environment_factory, make_config, registries
from saferl.engine import checkpoint
from saferl.engine.devices import resolve_device
from saferl.engine.evaluator import evaluate
from saferl.engine.logger import append_rows, trim_rows, write_json
from saferl.engine.runtime import Runtime


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def git(command):
    try:
        return subprocess.check_output(
            ["git", *command], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _space_identity(space):
    identity = {
        "type": f"{type(space).__module__}.{type(space).__qualname__}",
        "description": repr(space),
    }
    if isinstance(space, spaces.Dict):
        identity["children"] = [
            (name, _space_identity(child)) for name, child in space.spaces.items()
        ]
    elif isinstance(space, spaces.Tuple):
        identity["children"] = [_space_identity(child) for child in space.spaces]
    else:
        for field in ("low", "high", "nvec", "start"):
            if hasattr(space, field):
                value = np.asarray(getattr(space, field))
                identity[field] = {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "hash": hashlib.sha256(value.tobytes()).hexdigest(),
                }
    return identity


def open_env(stack, factory, shift=None):
    env = factory(shift)
    stack.callback(env.close)
    return env


def build_algorithm(cfg, algorithm_cfg, spec, algorithms, device):
    implementation = algorithms.resolve(algorithm_cfg.name)
    implementation.capabilities.validate(spec, tuple(cfg.training_evidence), cfg.training.lanes)
    algorithm = implementation()
    settings = OmegaConf.to_container(cfg.network, resolve=True) | OmegaConf.to_container(
        algorithm_cfg.kwargs, resolve=True
    )
    algorithm.setup(spec, settings | {"device": device, "cost_limit": cfg.cost_limit})
    return algorithm


def scenario_envs(stack, cfg, factory):
    nominal = open_env(stack, factory)
    environments = {"nominal": nominal}
    for name, kwargs in cfg.evaluation.shifts.items():
        shift = open_env(stack, factory, OmegaConf.to_container(kwargs, resolve=True))
        base, candidate = nominal.get_spec(), shift.get_spec()
        if any(
            getattr(base, key) != getattr(candidate, key)
            for key in (
                "name",
                "version",
                "observation_space",
                "action_space",
                "reward_definition",
                "cost_definition",
                "action_semantics",
                "horizon",
                "cost_dimensions",
            )
        ):
            raise ValueError(f"Evaluation shift {name!r} changes task semantics or spaces")
        environments[name] = shift
    return environments


def evaluation_kwargs(cfg, device):
    return {
        "seeds": list(cfg.evaluation.seeds),
        "cost_limit": cfg.cost_limit,
        "deterministic": cfg.evaluation.deterministic,
        "tail": cfg.evaluation.tail_fraction,
        "device": device,
    }


def _metadata(cfg, algo, spec, algorithm, seed, run_id, resolved, device):
    protocol = {
        key: resolved[key]
        for key in (
            "name",
            "version",
            "environment",
            "evaluation",
            "cost_limit",
            "training_evidence",
            "checkpoint_selection",
            "comparison",
            "tuning_budget",
            "external_datasets",
        )
    }
    protocol["training"] = resolved["training"] | {"device": device}
    if cfg.comparison == "controlled":
        protocol["network"] = resolved["network"]
    protocol["task"] = {
        "name": spec.name,
        "version": spec.version,
        "observation": _space_identity(spec.observation_space),
        "action": _space_identity(spec.action_space),
        "reward": spec.reward_definition,
        "cost": spec.cost_definition,
        "action_semantics": spec.action_semantics,
        "horizon": spec.horizon,
        "cost_dimensions": spec.cost_dimensions,
        "partial_observability": spec.partial_observability,
    }
    status = git(["status", "--porcelain"])
    return {
        "run_id": run_id,
        "benchmark": cfg.name,
        "benchmark_version": cfg.version,
        "environment": cfg.environment.name,
        "environment_version": spec.version,
        "algorithm": algo.name,
        "method": algo.label or algo.name,
        "algorithm_version": algorithm.version,
        "method_hash": digest(
            {
                "version": algorithm.version,
                "class": f"{type(algorithm).__module__}:{type(algorithm).__qualname__}",
                "algorithm": next(
                    item
                    for item in resolved["algorithms"]
                    if (item["label"] or item["name"]) == (algo.label or algo.name)
                ),
                "network": resolved["network"],
            }
        ),
        "seed": seed,
        "status": "running",
        "started_at": timestamp(),
        "git_commit": git(["rev-parse", "HEAD"]),
        "git_dirty": bool(status) if status is not None else None,
        "configuration_hash": digest(resolved),
        "protocol_hash": digest(protocol),
        "protocol": protocol,
        "information_access": {
            "policy_space": repr(spec.observation_space),
            "training_only": list(cfg.training_evidence),
            "evaluation_only": ["success", "collision"],
        },
        "parameter_count": algorithm.parameter_count(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "device": device,
            "requested_device": cfg.training.device,
            "torch_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda:") else None,
        },
        "dependencies": {
            d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]
        },
    }


def run(cfg, algorithm_index, seed, resume=None, *, stop_at=None, on_checkpoint=None):
    algo = cfg.algorithms[algorithm_index]
    if seed not in cfg.training.seeds:
        raise ValueError("Run seed must be declared in the benchmark")
    run_dir = (
        Path(resume).resolve().parent.parent
        if resume
        else Path(cfg.logging.results)
        / cfg.name
        / cfg.environment.name
        / (algo.label or algo.name)
        / f"seed-{seed}-{uuid4().hex[:12]}"
    )
    run_dir.mkdir(parents=True, exist_ok=bool(resume))
    lock = FileLock(run_dir / ".run.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as error:
        raise ValueError(f"Another process is writing run {run_dir}") from error
    try:
        previous = checkpoint.load(resume) if resume else None
        return _execute(cfg, algorithm_index, seed, run_dir, previous, stop_at, on_checkpoint)
    finally:
        lock.release()


def _execute(cfg, algorithm_index, seed, run_dir, previous, stop_at, on_checkpoint):
    algo = cfg.algorithms[algorithm_index]
    resolved = OmegaConf.to_container(cfg, resolve=True)
    requested = json.loads(json.dumps(resolved))
    if previous:
        if (algorithm_index, seed) != (previous["algorithm_index"], previous["seed"]):
            raise ValueError("Resume requires the checkpoint's algorithm and seed")
        previous_config = make_config(values=previous["config"])
        previous_resolved = OmegaConf.to_container(previous_config, resolve=True)
        stored = json.loads(json.dumps(previous_resolved))
        options = stored["algorithms"][algorithm_index]["kwargs"]
        supplied = requested["algorithms"][algorithm_index]["kwargs"]
        if any(key not in options or options[key] != value for key, value in supplied.items()):
            raise ValueError("Resume requires the checkpoint's algorithm options")
        stored["algorithms"][algorithm_index]["kwargs"] = supplied
        if stored != requested:
            raise ValueError("Resume requires the checkpoint's configuration")
        cfg = previous_config
        algo = cfg.algorithms[algorithm_index]
        resolved = OmegaConf.to_container(cfg, resolve=True)
    if stop_at is not None and stop_at not in cfg.evaluation.milestones:
        raise ValueError("A staged stop must be an evaluation milestone")
    limit = cfg.training.steps if stop_at is None else stop_at
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    if previous:
        metadata = json.loads(metadata_path.read_text())
        metadata.update(status="running", resumed_at=timestamp())
        metadata.pop("error", None)
        metadata.pop("completed_at", None)
    else:
        metadata = {
            "run_id": run_dir.name,
            "benchmark": cfg.name,
            "benchmark_version": cfg.version,
            "environment": cfg.environment.name,
            "algorithm": algo.name,
            "method": algo.label or algo.name,
            "seed": seed,
            "status": "running",
            "started_at": timestamp(),
            "configuration_hash": digest(resolved),
        }
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    write_json(metadata_path, metadata)
    try:
        requested_device = (
            previous.get("device", cfg.training.device) if previous else cfg.training.device
        )
        device = resolve_device(requested_device)
        use_cuda = device.startswith("cuda:")
        checkpoint.seed_all(seed, use_cuda)
        algorithms, environments = registries(cfg)
        factory = environment_factory(cfg, environments)
        if issubclass(environments.resolve(cfg.environment.name), BaseTaskEnv):
            raise ValueError("Task-aware environments require a task-aware training runtime")
        with ExitStack() as stack:
            train_envs = [open_env(stack, factory) for _ in range(cfg.training.lanes)]
            spec = train_envs[0].get_spec()
            algorithm = build_algorithm(cfg, algo, spec, algorithms, device)
            with checkpoint.isolated_rng(cfg.evaluation.seeds[0]):
                eval_envs = scenario_envs(stack, cfg, factory)
            runtime = Runtime(
                train_envs,
                seed,
                cfg.training_evidence,
                [*cfg.evaluation.seeds, *cfg.evaluation.reserved_test_seeds],
            )
            effective = algorithm.effective_config()
            if effective is not None:
                resolved["algorithms"][algorithm_index]["kwargs"] = {
                    key: value
                    for key, value in effective.items()
                    if key not in {"device", "cost_limit"} and key not in cfg.network
                } | resolved["algorithms"][algorithm_index]["kwargs"]
                resolved = json.loads(json.dumps(resolved))
            if previous and previous_resolved != resolved:
                raise ValueError("Resume requires the checkpoint's effective configuration")
            if not previous and resolved != requested:
                OmegaConf.save(OmegaConf.create(resolved), run_dir / "config.yaml", resolve=True)
            writer = None
            if cfg.logging.tensorboard:
                from torch.utils.tensorboard import SummaryWriter

                writer = SummaryWriter(
                    str(run_dir / "logs"),
                    purge_step=previous["runtime"]["counters"]["real_interactions"] + 1
                    if previous
                    else None,
                )
                stack.callback(writer.close)
            training_time = 0.0
            latest = {}
            if previous:
                algorithm.load_state_dict(previous["algorithm"])
                exact = runtime.load_state_dict(previous["runtime"])
                if not exact:
                    algorithm.on_environment_reset()
                checkpoint.restore_rng(previous["rng"])
                metadata["environment_state_restored"] = exact
                snapshots = previous["runtime"]["environment"]
                if (
                    exact
                    and snapshots
                    and all(snapshot and snapshot.get("episode_boundary") for snapshot in snapshots)
                ):
                    metadata.update(
                        environment_restart="episode_boundary", resume_step=runtime.step_count
                    )
                training_time = previous["training_time"]
                latest = previous["latest"]
                for filename in ("train_metrics.csv", "eval_metrics.csv", "episode_metrics.csv"):
                    trim_rows(run_dir / filename, runtime.step_count)
            else:
                metadata = _metadata(
                    cfg, algo, spec, algorithm, seed, run_dir.name, resolved, device
                )
            write_json(metadata_path, metadata)
            initial_pending = cfg.evaluation.initial_checkpoint and not previous
            while initial_pending or runtime.step_count < limit:
                interval = cfg.evaluation.interval
                target = min(limit, (runtime.step_count // interval + 1) * interval)
                if cfg.evaluation.milestones:
                    target = next(
                        step for step in cfg.evaluation.milestones if step > runtime.step_count
                    )
                if initial_pending:
                    target = 0
                    initial_pending = False
                else:
                    runtime.target = target
                    start = perf_counter()
                    algorithm.train_until(runtime, target)
                    if use_cuda:
                        torch.cuda.synchronize(device)
                    training_time += perf_counter() - start
                if runtime.step_count != target:
                    raise RuntimeError(
                        f"Algorithm stopped at {runtime.step_count}; expected {target}"
                    )
                evaluation_rows, episode_rows = [], []
                for name, env in eval_envs.items():
                    metrics, episodes = evaluate(algorithm, env, **evaluation_kwargs(cfg, device))
                    runtime.counters.evaluation_interactions += sum(
                        row["length"] for row in episodes
                    )
                    labels = {"step": target, "scenario": name}
                    evaluation_rows.append(labels | metrics)
                    episode_rows.extend(labels | row for row in episodes)
                    latest[name] = metrics
                    if writer:
                        for key, value in metrics.items():
                            if value is not None:
                                writer.add_scalar(f"{name}/{key}", value, target)
                counters = asdict(runtime.counters)
                if not cfg.evaluation.initial_checkpoint and not counters["simulator_step_reports"]:
                    counters.pop("simulator_steps")
                    counters.pop("simulator_step_reports")
                counters.update(runtime.training_episode_metrics())
                append_rows(
                    run_dir / "train_metrics.csv",
                    [
                        {
                            "step": target,
                            **counters,
                            "training_seconds": training_time,
                            **algorithm.training_diagnostics(),
                        },
                    ],
                )
                append_rows(run_dir / "eval_metrics.csv", evaluation_rows)
                append_rows(run_dir / "episode_metrics.csv", episode_rows)
                state = {
                    "config": resolved,
                    "device": device,
                    "algorithm_index": algorithm_index,
                    "seed": seed,
                    "algorithm": algorithm.state_dict(),
                    "runtime": runtime.state_dict(),
                    "rng": checkpoint.rng_state(),
                    "training_time": training_time,
                    "latest": latest,
                }
                checkpoint.save(run_dir / "checkpoints" / "latest.pt", state)
                if cfg.evaluation.milestones:
                    snapshot = run_dir / "checkpoints" / f"step-{target}.pt"
                    if not snapshot.exists():
                        snapshot.hardlink_to(run_dir / "checkpoints" / "latest.pt")
                if on_checkpoint is not None:
                    with checkpoint.isolated_rng(seed, use_cuda):
                        on_checkpoint(
                            run_dir,
                            target,
                            evaluation_rows[0],
                            counters | {"training_seconds": training_time},
                        )
            write_json(
                run_dir / "summary.json",
                {
                    "step": runtime.step_count,
                    "evaluation": latest,
                    "counters": asdict(runtime.counters),
                    "training_seconds": training_time,
                    "parameter_count": algorithm.parameter_count(),
                    "wall_seconds_since_run_start": (
                        datetime.now(timezone.utc) - datetime.fromisoformat(metadata["started_at"])
                    ).total_seconds(),
                    "checkpoint": "checkpoints/latest.pt",
                },
            )
        metadata.update(
            status="completed" if runtime.step_count == cfg.training.steps else "paused",
            completed_at=timestamp(),
        )
    except BaseException as error:
        metadata.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
            completed_at=timestamp(),
        )
        raise
    finally:
        write_json(metadata_path, metadata)
    return run_dir


def evaluate_checkpoint(path, device="auto"):
    device = resolve_device(device)
    state = checkpoint.load(path)
    cfg = make_config(values=state["config"])
    algorithms, environments = registries(cfg)
    with ExitStack() as stack:
        factory = environment_factory(cfg, environments)
        envs = scenario_envs(stack, cfg, factory)
        algorithm = build_algorithm(
            cfg,
            cfg.algorithms[state["algorithm_index"]],
            envs["nominal"].get_spec(),
            algorithms,
            device,
        )
        algorithm.load_state_dict(state["algorithm"])
        return {
            name: evaluate(algorithm, env, **evaluation_kwargs(cfg, device))[0]
            for name, env in envs.items()
        }
