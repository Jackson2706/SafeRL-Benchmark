"""Run task evaluation from a framework checkpoint and explicit adaptation config."""

import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np

from omegaconf import OmegaConf

from saferl.config import environment_factory, make_config, registries
from saferl.core.adaptation import AdaptationProtocol, FeedbackAccess
from saferl.core.base_algorithm import TaskAlgorithm
from saferl.core.base_environment import BaseTaskEnv
from saferl.engine.adaptation_evaluator import evaluate_adaptation, summarize_tasks
from saferl.engine.checkpoint import load
from saferl.engine.devices import resolve_device
from saferl.engine.logger import append_rows, write_json
from saferl.engine.trainer import build_algorithm, digest, open_env


def _trace_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported adaptation trace value {type(value)}")


def evaluate_task_checkpoint(path, cfg, output, device="auto", *, trace=False):
    if cfg.adaptation is None:
        raise ValueError("Provide an explicit adaptation configuration")
    saved = load(path)
    trained = make_config(values=saved["config"])
    algorithms, _ = registries(trained)
    _, environments = registries(cfg)
    entry = trained.algorithms[saved["algorithm_index"]]
    if not issubclass(algorithms.resolve(entry.name), TaskAlgorithm):
        raise ValueError(f"{entry.name} does not implement task adaptation")
    if not issubclass(environments.resolve(cfg.environment.name), BaseTaskEnv):
        raise ValueError("Select a task-aware evaluation environment")
    adapt = cfg.adaptation
    protocol = AdaptationProtocol(
        adapt.episodes,
        adapt.steps_per_task,
        FeedbackAccess(adapt.reward_feedback, adapt.cost_feedback),
        adapt.deterministic,
    )
    device = resolve_device(device)
    with ExitStack() as stack:
        env = open_env(stack, environment_factory(cfg, environments))
        tasks = env.tasks(adapt.split, adapt.task_seed)[: adapt.task_count]
        if len(tasks) != adapt.task_count:
            raise ValueError("The task pool contains fewer tasks than requested")
        if saved.get("kind") == "offline":
            evaluated = {task.identifier for task in tasks}
            if evaluated & set(saved["training_task_ids"]) or not evaluated <= set(
                saved["held_out_task_ids"]
            ):
                raise ValueError(
                    "Evaluation task IDs must be declared as held-out by offline training"
                )
        env.set_task(tasks[0])
        spec = env.get_spec()
        algorithm = build_algorithm(trained, entry, spec, algorithms, device)
        algorithm.load_state_dict(saved["algorithm"])
        decisions = []

        def record(
            task, episode, interaction, observation, action, prior, after, transition, policy
        ):
            decisions.append(
                {
                    "task": task.identifier,
                    "task_parameters": task.parameters,
                    "episode": episode,
                    "interaction": interaction,
                    "observation": observation,
                    "action": action,
                    "reward": transition.reward,
                    "cost": transition.cost,
                    "certificate": policy.decision_diagnostics(prior),
                    "next_observation": transition.observation,
                    "oracle_risks": transition.evaluation.behavior_risks,
                    "aborted": transition.evaluation.aborted,
                    "measurements_after": [
                        (key, value) for key, value in getattr(after, "measurements", {}).items()
                    ],
                    "trials_after": [
                        (key, value) for key, value in getattr(after, "local_trials", {}).items()
                    ],
                }
            )

        rows = evaluate_adaptation(
            algorithm, env, tasks, protocol, device, record if trace else None
        )
        configuration = OmegaConf.to_container(cfg, resolve=True)
        identity = digest(
            {
                "environment": configuration["environment"],
                "specification": (spec.name, spec.version),
                "tasks": [asdict(task) for task in tasks],
                "protocol": asdict(protocol),
                "fixed_reporting_limit": cfg.cost_limit,
                "tail_fraction": cfg.evaluation.tail_fraction,
            }
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if trace:
        with (output / "decisions.jsonl").open("w") as stream:
            for decision in decisions:
                stream.write(json.dumps(decision, default=_trace_value, allow_nan=False) + "\n")
    append_rows(
        output / "adaptation_metrics.csv",
        [
            {
                "environment": cfg.environment.name,
                "algorithm": entry.label or entry.name,
                "protocol_hash": identity,
                "source": "independent",
                "train_seed": saved["seed"],
                **row,
            }
            for row in rows
        ],
    )
    summaries = summarize_tasks(
        rows, cost_limit=cfg.cost_limit, tail_fraction=cfg.evaluation.tail_fraction
    )
    append_rows(output / "task_metrics.csv", summaries)
    write_json(
        output / "summary.json",
        {
            "source": "independent",
            "protocol_hash": identity,
            "checkpoint": str(path),
            "test_adaptation_interactions": sum(row["length"] for row in rows),
            "test_gradient_updates": sum(row["gradient_updates"] for row in rows),
            "mean_final_return": sum(row["final_return"] for row in summaries) / len(summaries),
            "mean_final_cost": sum(row["final_cost"] for row in summaries) / len(summaries),
            "device": device,
        },
    )
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    return output


def evaluate_controlled_manifest(
    algorithm, case, manifest, binding, *, checkout, phase, sweep=None, device="auto"
):
    """Evaluate a supplied learner using the shared registry and phase-scoped manifest."""
    from saferl.controlled import validate_controlled_binding
    from saferl.core.controlled_tasks import select_tasks

    validate_controlled_binding(case, manifest, binding)
    if phase not in ("validation", "tuning", "final"):
        raise ValueError("Controlled evaluation supports validation, tuning and final phases")
    split = "test" if phase == "final" else "validation"
    tasks = select_tasks(manifest, split, phase=phase, sweep=sweep)
    if (
        not isinstance(algorithm, TaskAlgorithm)
        or algorithm.adaptation_mode != case["method"]["adaptation"]
    ):
        raise ValueError("Algorithm adaptation mode differs from the controlled case")
    environment = case["environment"]
    cfg = make_config(
        values={
            "environment": {
                "name": environment["name"],
                "kwargs": {
                    "checkout": str(checkout),
                    "horizon": environment["horizon"],
                    "episodes": environment["adaptation_episodes"],
                },
            },
        }
    )
    _, registry = registries(cfg)
    protocol = AdaptationProtocol(
        environment["adaptation_episodes"],
        case["maximum_adaptation_steps"],
        FeedbackAccess(
            case["protocol"]["reward_feedback"],
            case["protocol"]["cost_feedback"],
            raw_reward=case["protocol"]["reward_feedback_unit"] == "raw",
        ),
        case["protocol"]["deterministic_actions"],
        case["protocol"]["budget_violation_tolerance"],
    )
    with ExitStack() as stack:
        env = open_env(stack, environment_factory(cfg, registry))
        env.set_task(tasks[0])
        spec = env.get_spec()
        if spec.version != environment["revision"] or spec.horizon != environment["horizon"]:
            raise ValueError("Actual simulator version or horizon differs from the controlled case")
        algorithm.capabilities.validate(spec, ())
        rows = evaluate_adaptation(algorithm, env, tasks, protocol, resolve_device(device))
    return [
        {
            "environment": environment["name"],
            "method": case["method"]["name"],
            "comparison_hash": case["comparison_hash"],
            "source": case["protocol"]["source"],
            "evaluation_phase": phase,
            "budget_sweep": sweep,
            **row,
        }
        for row in rows
    ]
