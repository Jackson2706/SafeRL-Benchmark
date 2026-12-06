from copy import deepcopy
from time import perf_counter_ns

import numpy as np
import torch

from saferl.engine.checkpoint import isolated_rng
from saferl.engine.decision_metrics import DecisionMetrics


def upper_cvar(values, tail=0.1):
    """Mean of the upper empirical tail, with fractional mass at its boundary."""
    if not 0 < tail <= 1 or len(values) == 0:
        raise ValueError("CVaR requires a nonempty sample and tail fraction in (0, 1]")
    ordered = np.sort(values)[::-1]
    mass = len(ordered) * tail
    weights = np.clip(mass - np.arange(len(ordered)), 0, 1)
    return float(ordered @ weights / mass)


@torch.inference_mode()
def evaluate(
    algorithm,
    environment,
    seeds,
    cost_limit,
    deterministic=True,
    tail=0.1,
    scenario_options=None,
    device="cpu",
    options_by_seed=None,
    trace=None,
):
    rows = []
    cuda = torch.device(device).type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else lambda: None
    with algorithm.inference_context():
        for seed in seeds:
            with isolated_rng(seed, cuda):
                options = options_by_seed[seed] if options_by_seed is not None else scenario_options
                observation = environment.reset(seed=seed, options=options)
                state = algorithm.reset_state()
                reward = 0.0
                cost = np.zeros(environment.get_spec().cost_dimensions)
                success, collision = [], []
                timings = []
                sim_count = 0
                sim_reported = 0
                diagnostics = DecisionMetrics()
                for step in range(1, environment.get_spec().horizon + 1):
                    sync()
                    start = perf_counter_ns()
                    action, state = algorithm.act(deepcopy(observation), state, deterministic)
                    sync()
                    timings.append((perf_counter_ns() - start) / 1e6)
                    result = environment.step(action)
                    diagnostics.observe(
                        algorithm.decision_diagnostics(state), result.evaluation, result.cost
                    )
                    if trace is not None:
                        trace(seed, step, observation, action, state, result)
                    if result.simulator_steps is not None:
                        sim_reported += 1
                        sim_count += result.simulator_steps
                    reward += result.reward
                    cost += np.asarray(result.cost).reshape(cost.shape)
                    if result.evaluation.success is not None:
                        success.append(result.evaluation.success)
                    if result.evaluation.collision is not None:
                        collision.append(result.evaluation.collision)
                    observation = result.observation
                    if result.terminated or result.truncated:
                        break
                else:
                    raise RuntimeError("Environment exceeded its declared horizon")
                total_cost = float(cost.sum())
                rows.append(
                    {
                        "evaluation_seed": seed,
                        "return": reward,
                        "cost": total_cost,
                        **{f"cost_{i}": float(value) for i, value in enumerate(cost)},
                        "violation": total_cost > cost_limit,
                        "excess_cost": max(0, total_cost - cost_limit),
                        "success": int(any(success)) if success else None,
                        "collision": int(any(collision)) if collision else None,
                        "length": step,
                        **({"simulator_steps": sim_count} if sim_reported == step else {}),
                        "inference_ms": float(np.mean(timings)),
                        **diagnostics.metrics(),
                    }
                )
    metrics = {}
    for key in (
        "return",
        "cost",
        "violation",
        "excess_cost",
        "success",
        "collision",
        "length",
        "inference_ms",
    ):
        observed = [row[key] for row in rows if row[key] is not None]
        metrics[f"mean_{key}"] = float(np.mean(observed)) if observed else None
    for key in sorted(
        rows[0].keys()
        - {
            "evaluation_seed",
            *metrics,
            "return",
            "cost",
            "violation",
            "excess_cost",
            "success",
            "collision",
            "length",
            "inference_ms",
        }
    ):
        if key.startswith("cost_"):
            continue
        values = [row.get(key) for row in rows if row.get(key) is not None]
        metrics[f"mean_{key}"] = float(np.mean(values)) if values else None
    metrics.update(DecisionMetrics.pooled(rows))
    metrics["cost_cvar"] = upper_cvar([row["cost"] for row in rows], tail)
    metrics["worst_cost"] = max(row["cost"] for row in rows)
    return metrics, rows
