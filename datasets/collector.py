"""Collect the complete learning curve of an existing teacher algorithm."""

from contextlib import ExitStack
from pathlib import Path

from gymnasium import spaces
from omegaconf import OmegaConf

from saferl.config import environment_factory, registries
from saferl.core.base_environment import BaseTaskEnv
from saferl.datasets.learning_history import LearningHistoryWriter, file_sha256, validate_task_sets
from saferl.engine.checkpoint import seed_all
from saferl.engine.devices import resolve_device
from saferl.engine.logger import write_json
from saferl.engine.runtime import Runtime
from saferl.engine.trainer import build_algorithm, digest, open_env


def collect_teacher(cfg, teacher, output, *, task_id, held_out_tasks, seed):
    validate_task_sets([task_id], held_out_tasks)
    if cfg.training.lanes != 1 or seed not in cfg.training.seeds:
        raise ValueError("Use one training lane and a seed declared in the configuration")
    if cfg.training_evidence:
        raise ValueError("Portable teacher histories require a policy-observation-only teacher")
    candidates = [entry for entry in cfg.algorithms if (entry.label or entry.name) == teacher]
    if len(candidates) != 1:
        raise ValueError("Select a unique configured teacher name or label")
    algorithms, environments = registries(cfg)
    if issubclass(environments.resolve(cfg.environment.name), BaseTaskEnv):
        raise ValueError(
            "Reference task teachers require a verified inner-boundary training adapter"
        )
    device = resolve_device(cfg.training.device)
    seed_all(seed, device.startswith("cuda:"))
    factory = environment_factory(cfg, environments)
    output = Path(output)
    with ExitStack() as stack:
        env = open_env(stack, factory)
        spec = env.get_spec()
        if cfg.environment.name == "gridworld" and "hazard" in cfg.environment.kwargs:
            hazard = cfg.environment.kwargs.hazard
            expected = f"hazard-{hazard[0]}-{hazard[1]}"
            if task_id != expected:
                raise ValueError(f"Fixed GridWorld task ID must match its layout: {expected}")
        if spec.cost_dimensions != 1:
            raise ValueError("This history format supports scalar safety cost")
        algorithm = build_algorithm(cfg, candidates[0], spec, algorithms, device)
        output.mkdir(parents=True, exist_ok=False)
        pending = output / "transitions.partial"
        with pending.open("x") as stream:
            observer = LearningHistoryWriter(stream, spec, task_id, teacher, seed)
            runtime = Runtime([env], seed, reserved_seeds=cfg.evaluation.seeds, observer=observer)
            runtime.target = cfg.training.steps
            algorithm.train_until(runtime, runtime.target)
            if runtime.step_count != runtime.target:
                raise RuntimeError("Teacher did not consume its declared interaction budget")
        path = output / "transitions.jsonl"
        pending.replace(path)
        configuration = OmegaConf.to_container(cfg, resolve=True)
        write_json(
            output / "manifest.json",
            {
                "format": 1,
                "split": "train",
                "task_ids": [task_id],
                "teacher": teacher,
                "seed": seed,
                "teacher_version": algorithm.version,
                "device": device,
                "environment": spec.name,
                "environment_version": spec.version,
                "observation_features": spaces.flatdim(spec.observation_space),
                "action_space": repr(spec.action_space),
                "real_interactions": runtime.step_count,
                "optimizer_updates": runtime.counters.gradient_updates,
                "sha256": file_sha256(path),
                "configuration_hash": digest(configuration),
                "effective_teacher_options": algorithm.effective_config(),
            },
        )
        OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    return output
