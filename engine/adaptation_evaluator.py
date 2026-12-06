"""Counted task evaluation with explicit policy feedback and task-state ownership."""

from contextlib import nullcontext
from copy import deepcopy
from time import perf_counter
from typing import Sequence

import numpy as np
import torch

from saferl.core.adaptation import AdaptationProtocol, PolicyFeedback, TaskContext
from saferl.core.base_algorithm import TaskAlgorithm
from saferl.core.base_environment import BaseTaskEnv
from saferl.core.task import Task
from saferl.engine.checkpoint import isolated_rng
from saferl.engine.decision_metrics import DecisionMetrics


def evaluate_adaptation(
    algorithm: TaskAlgorithm,
    environment: BaseTaskEnv,
    tasks: Sequence[Task],
    protocol: AdaptationProtocol,
    device: str = "cpu",
    trace=None,
) -> list[dict]:
    if not tasks or len({task.identifier for task in tasks}) != len(tasks):
        raise ValueError("Adaptation requires distinct evaluation task identifiers")
    if any(task.split == "train" for task in tasks):
        raise ValueError("Training tasks are forbidden in adaptation evaluation")
    gradient = algorithm.adaptation_mode == "gradient"
    if not algorithm.capabilities.task_aware or not (
        algorithm.capabilities.gradient_adaptation
        if gradient
        else algorithm.capabilities.frozen_adaptation
    ):
        raise ValueError("The algorithm has not declared support for this adaptation mode")
    cuda = torch.device(device).type == "cuda"
    initialization = deepcopy(algorithm.state_dict())
    results = []
    try:
        for task in tasks:
            algorithm.load_state_dict(deepcopy(initialization))
            inference = nullcontext() if gradient else torch.inference_mode()
            with isolated_rng(task.seed, cuda), inference:
                results.extend(
                    _one_task(algorithm, environment, task, protocol, gradient, device, trace)
                )
    finally:
        algorithm.load_state_dict(initialization)
    return results


def _one_task(algorithm, environment, task, protocol, gradient, device, trace):
    environment.set_task(task)
    observation = environment.reset(seed=task.seed)
    with torch.no_grad():
        state = algorithm.begin_task(TaskContext(protocol.episodes))
    interactions = 0
    total_reward = total_cost = 0.0
    try:
        for episode in range(protocol.episodes):
            with torch.no_grad():
                state = algorithm.begin_episode(deepcopy(observation), state)
            reward = raw_reward = cost = latency = 0.0
            diagnostics = DecisionMetrics()
            simulator_steps = 0
            simulator_count_available = True
            for length in range(1, environment.get_spec().horizon + 1):
                if interactions >= protocol.steps_per_task:
                    raise ValueError(f"Adaptation budget exhausted in task {task.identifier}")
                if torch.device(device).type == "cuda":
                    torch.cuda.synchronize(device)
                start = perf_counter()
                with torch.no_grad(), algorithm.inference_context():
                    action, state = algorithm.act(
                        deepcopy(observation), state, protocol.deterministic
                    )
                if torch.device(device).type == "cuda":
                    torch.cuda.synchronize(device)
                latency += perf_counter() - start
                outcome = environment.step_task(action)
                interactions += 1
                if outcome.simulator_steps is None:
                    simulator_count_available = False
                else:
                    simulator_steps += outcome.simulator_steps
                transition = outcome.step
                diagnostics.observe(
                    algorithm.decision_diagnostics(state), transition.evaluation, transition.cost
                )
                reward += transition.reward
                raw_signal = transition.reward if outcome.raw_reward is None else outcome.raw_reward
                raw_reward += raw_signal
                feedback_reward = raw_signal if protocol.feedback.raw_reward else transition.reward
                cost += float(np.sum(transition.cost))
                feedback = PolicyFeedback(
                    deepcopy(observation),
                    deepcopy(action),
                    feedback_reward if protocol.feedback.reward else None,
                    deepcopy(transition.cost) if protocol.feedback.cost else None,
                    deepcopy(transition.observation)
                    if not outcome.post_reset_observation
                    else None,
                    outcome.episode_end,
                    outcome.task_end,
                    transition.terminated,
                    transition.truncated,
                )
                prior_state = state
                with torch.no_grad():
                    state = algorithm.observe(feedback, state)
                if trace is not None:
                    trace(
                        task,
                        episode,
                        interactions,
                        observation,
                        action,
                        prior_state,
                        state,
                        transition,
                        algorithm,
                    )
                observation = transition.observation
                if outcome.episode_end:
                    break
            else:
                raise RuntimeError(f"Task {task.identifier} exceeded its declared episode horizon")
            start = perf_counter()
            with torch.set_grad_enabled(gradient):
                update = algorithm.end_episode(state)
            if not gradient and update.gradient_updates:
                raise ValueError("Frozen adaptation reported a gradient update")
            state = update.state
            total_reward += reward
            total_cost += cost
            budget = task.parameters.get("budget")
            scope = task.parameters.get("budget_scope")
            normalization = task.parameters.get("cost_normalization_divisor")
            threshold = budget + protocol.budget_tolerance if budget is not None else None
            yield {
                "task_id": task.identifier,
                "split": task.split,
                "evaluation_seed": task.seed,
                "episode": episode,
                "return": reward,
                "raw_return": raw_reward,
                "cost": cost,
                "raw_cost": cost,
                "normalized_cost": cost / normalization if normalization else None,
                "budget": budget,
                "budget_scope": scope,
                "episode_budget_violation": cost > threshold
                if scope == "episode" and threshold is not None
                else None,
                "task_budget_violation": (
                    total_cost > threshold
                    if scope == "task"
                    and threshold is not None
                    and episode + 1 == protocol.episodes
                    else None
                ),
                "simulator_steps": simulator_steps if simulator_count_available else None,
                "length": length,
                "cumulative_return": total_reward,
                "cumulative_cost": total_cost,
                "gradient_updates": update.gradient_updates,
                "inference_ms": 1e3 * latency / length,
                "adaptation_ms": 1e3 * (perf_counter() - start),
                **diagnostics.metrics(),
            }
            if episode + 1 < protocol.episodes:
                if outcome.task_end:
                    raise ValueError(f"Task {task.identifier} ended before all adaptation episodes")
                observation = outcome.next_episode_observation
                if observation is None:
                    observation = environment.reset()
    finally:
        with torch.no_grad():
            algorithm.end_task(state)


def summarize_tasks(rows, *, cost_limit, tail_fraction):
    """Reduce complete adaptation tracks without treating episodes as independent tasks."""
    from collections import defaultdict

    from saferl.engine.evaluator import upper_cvar

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(row)
    summaries = []
    for task_id, track in grouped.items():
        costs = [row["cost"] for row in track]
        returns = [row["return"] for row in track]
        final = track[-1]
        summaries.append(
            {
                "task_id": task_id,
                "evaluation_seed": final["evaluation_seed"],
                "episodes": len(track),
                "interactions": sum(row["length"] for row in track),
                "gradient_updates": sum(row["gradient_updates"] for row in track),
                "mean_return": float(np.mean(returns)),
                "mean_cost": float(np.mean(costs)),
                "final_return": returns[-1],
                "final_cost": costs[-1],
                "return_auc": float(np.trapz(returns)) if len(track) > 1 else None,
                "cost_auc": float(np.trapz(costs)) if len(track) > 1 else None,
                "cost_cvar": upper_cvar(costs, tail_fraction),
                "fixed_limit_violation_rate": float(np.mean(np.asarray(costs) > cost_limit)),
                "fixed_limit_mean_excess": float(
                    np.mean(np.maximum(np.asarray(costs) - cost_limit, 0))
                ),
                "fixed_reporting_limit": cost_limit,
            }
        )
    return summaries
