"""Seed-level uncertainty and paired task contrasts for complete controlled cases."""

import json
from itertools import combinations

import numpy as np
import pandas as pd

from saferl.controlled import validate_observed_binding
from saferl.engine.controlled_accounting import ControlledAccounting


def summarize_controlled(plan, tasks, runs, *, bootstrap=2000, seed=42):
    """Keep failed and missing runs visible and abstain from incomplete inference."""
    if bootstrap < 1:
        raise ValueError("Bootstrap draws must be positive")
    run_key = ["environment", "method", "train_seed"]
    required_runs = {*run_key, "source", "configuration_hash", "status"}
    required_tasks = {
        *run_key,
        "source",
        "comparison_hash",
        "task_id",
        "episode",
        "raw_return",
        "raw_cost",
    }
    for frame, required in ((runs, required_runs), (tasks, required_tasks)):
        if not required <= set(frame.columns) or frame[list(required)].isna().any().any():
            raise ValueError("Controlled inputs are missing fields or contain null values")
        if set(frame["source"]) - {"independent"}:
            raise ValueError("Controlled analysis accepts only independently trained runs")
    if runs.duplicated(run_key).any() or tasks.duplicated([*run_key, "task_id", "episode"]).any():
        raise ValueError("Duplicate controlled run or task coordinate")
    if "evaluation_phase" in tasks and not tasks.evaluation_phase.eq("final").all():
        raise ValueError("Controlled inference accepts only final evaluation rows")
    if "budget_sweep" in tasks and tasks.budget_sweep.fillna("nominal").nunique() > 1:
        raise ValueError("Analyze each budget sweep level separately")
    if not np.isfinite(tasks[["raw_return", "raw_cost"]]).all().all():
        raise ValueError("Controlled metrics must be finite")

    rng = np.random.default_rng(seed)
    cases = {(case["environment"]["name"], case["method"]["name"]): case for case in plan["cases"]}
    if set(runs[["environment", "method"]].itertuples(index=False, name=None)) - cases.keys() or (
        set(tasks[["environment", "method"]].itertuples(index=False, name=None)) - cases.keys()
    ):
        raise ValueError("Input includes algorithm-environment pairs outside the controlled plan")
    coverage, results, paired = [], [], []
    complete = {}
    for (environment, method), case in cases.items():
        expected = set(case["training"]["seeds"])
        reported = runs[(runs.environment == environment) & (runs.method == method)]
        observed = tasks[(tasks.environment == environment) & (tasks.method == method)]
        if (
            not reported.train_seed.isin(expected).all()
            or not observed.train_seed.isin(expected).all()
        ):
            raise ValueError(f"Unplanned training seed for {environment}/{method}")
        if not reported.configuration_hash.eq(case["configuration_hash"]).all() or (
            not observed.comparison_hash.eq(case["comparison_hash"]).all()
        ):
            raise ValueError(f"Incompatible result protocol for {environment}/{method}")
        statuses = dict(zip(reported.train_seed, reported.status, strict=True))
        expected_tasks = {
            f"{environment}-test-{index:04d}" for index in range(case["protocol"]["test_tasks"])
        }
        episodes = case["environment"]["adaptation_episodes"]
        for train_seed in sorted(expected):
            state = statuses.get(train_seed, "missing")
            subset = observed[observed.train_seed == train_seed]
            if state == "completed":
                record = reported[reported.train_seed == train_seed].iloc[0]
                try:
                    evidence = json.loads(record["binding"])
                    counters = ControlledAccounting(**json.loads(record["accounting"]))
                except (KeyError, TypeError, json.JSONDecodeError) as error:
                    raise ValueError(
                        "Completed runs require JSON binding and accounting evidence"
                    ) from error
                validate_observed_binding(case, evidence)
                counters.validate(case["method"]["accounting"], case["training"]["decisions"])
                coordinates = set(subset[["task_id", "episode"]].itertuples(index=False, name=None))
                if coordinates != {
                    (task, episode) for task in expected_tasks for episode in range(episodes)
                }:
                    state = "incomplete_task_rows"
            coverage.append(
                {
                    "environment": environment,
                    "method": method,
                    "train_seed": train_seed,
                    "status": state,
                }
            )
        if any(row["status"] != "completed" for row in coverage[-len(expected) :]):
            continue
        # Average each task's full adaptation track, then each seed's matched tasks.
        pairable = observed.groupby(["train_seed", "task_id"])[["raw_return", "raw_cost"]].mean()
        complete[environment, method] = pairable
        for metric, samples in pairable.groupby(level="train_seed").mean().items():
            results.append(
                {
                    "environment": environment,
                    "method": method,
                    "metric": metric,
                    **_estimate(samples, rng, bootstrap, case["protocol"]["confidence"]),
                }
            )
    for environment, first, second in (
        (environment, first, second)
        for environment in sorted({key[0] for key in complete})
        for first, second in combinations(
            sorted(method for env, method in complete if env == environment), 2
        )
    ):
        left_case, right_case = cases[environment, first], cases[environment, second]
        if left_case["comparison_hash"] != right_case["comparison_hash"]:
            continue
        differences = complete[environment, first] - complete[environment, second]
        for metric, samples in differences.groupby(level="train_seed").mean().items():
            paired.append(
                {
                    "environment": environment,
                    "method_a": first,
                    "method_b": second,
                    "metric": metric,
                    **_estimate(samples, rng, bootstrap, left_case["protocol"]["confidence"]),
                }
            )
    return pd.DataFrame(coverage), pd.DataFrame(results), pd.DataFrame(paired)


def _estimate(values, rng, draws, confidence):
    values = np.asarray(values)
    estimate = {
        "mean": float(values.mean()),
        "training_seeds": len(values),
        "ci_lower": None,
        "ci_upper": None,
    }
    if len(values) > 1:
        means = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
        tail = (1 - confidence) / 2
        estimate["ci_lower"], estimate["ci_upper"] = np.quantile(means, [tail, 1 - tail])
    return estimate
