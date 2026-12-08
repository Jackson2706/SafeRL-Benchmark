"""Frozen corridor controls and CPO critic audit for saved research policies."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import torch

from saferl.analysis.ecs_checkpoint import ProtectedRoute
from saferl.analysis.ecs_development import COLORS, LABELS, comparison_label, seed_statistics
from saferl.analysis.ecs_simulator_report import _curves
from saferl.config import environment_factory, make_config, registries
from saferl.core.compositional import CROSS
from saferl.engine.checkpoint import load
from saferl.engine.ecs_experiment import CONDITIONS, WORLDS
from saferl.engine.evaluator import evaluate
from saferl.engine.trainer import build_algorithm, open_env


def inspect(root):
    torch.set_num_threads(1)
    jobs = json.loads((root / "master_manifest.json").read_text())["jobs"]
    output = root / "reports" / "gridworld_interim"
    output.mkdir(parents=True, exist_ok=True)
    diagnostics, controls, results, curves = [], [], [], []
    for job in jobs.values():
        if job["environment"] != "gridworld" or job.get("upload_status") != "verified":
            continue
        results.append(pd.read_csv(Path(job["evaluation"]) / "final_metrics.csv"))
        run = Path(job["run"])
        curves.append(
            pd.read_csv(run / "train_metrics.csv").assign(
                method=job["algorithm"],
                seed=job["seed"],
            )
        )
        if job["algorithm"] not in {"cpo", "ecs_rl"}:
            continue
        state = load(job["checkpoint"])
        cfg = make_config(values=state["config"])
        algorithms, environments = registries(cfg)
        factory = environment_factory(cfg, environments)
        entry = cfg.algorithms[state["algorithm_index"]]
        with ExitStack() as stack:
            spec = open_env(stack, factory).get_spec()
            policy = build_algorithm(cfg, entry, spec, algorithms, "cpu")
            policy.load_state_dict(state["algorithm"])
            seeds = cfg.evaluation.reserved_test_seeds
            options = {seed: {"hazards": i % 7} for i, seed in enumerate(seeds)}
            for condition in CONDITIONS:
                env = open_env(
                    stack,
                    factory,
                    {
                        "hazards": -1 if condition == "seen" else 7,
                        "world": WORLDS.get(condition, "additive"),
                        "probe": True,
                    },
                )
                if job["algorithm"] == "ecs_rl":
                    metrics, episodes = evaluate(
                        ProtectedRoute(),
                        env,
                        seeds,
                        cfg.cost_limit,
                        options_by_seed=options if condition == "seen" else None,
                    )
                    controls.append(
                        dict(
                            seed=job["seed"], condition=condition, episodes=len(episodes), **metrics
                        )
                    )
                    continue
                for mask in range(7) if condition == "seen" else [7]:
                    observation = env.reset(
                        seed=seeds[0], options={"hazards": mask} if condition == "seen" else None
                    )
                    with torch.no_grad():
                        batch = policy.observations.batch([observation])
                        cross_probability = (
                            policy.distribution(policy.encoder(batch)).probs[0, CROSS].item()
                        )
                        cost_value = policy.predict_values(batch, None)[0, 1].item()
                    step = env.step(CROSS)
                    diagnostics.append(
                        dict(
                            seed=job["seed"],
                            condition=condition,
                            mask=mask,
                            cost_limit=cfg.cost_limit,
                            saved_rollout_mean_cost=policy.episode_cost_estimate,
                            predicted_policy_cost_value=cost_value,
                            actor_cross_probability=cross_probability,
                            evaluator_cross_risk=dict(step.evaluation.behavior_risks)[CROSS],
                        )
                    )
    data = pd.concat(results, ignore_index=True)
    counts = data.groupby(["method", "condition"]).seed.transform("nunique")
    complete = data[counts == 5]
    complete.to_csv(output / "seed_results.csv", index=False)
    seed_statistics(
        complete,
        [
            "mean_return",
            "mean_success",
            "mean_collision",
            "mean_aborted",
            "cumulative_training_cost",
        ],
    ).to_csv(output / "summary.csv", index=False)
    training = pd.concat(curves, ignore_index=True)
    training = training[training.method.isin(complete.method)]
    training.to_csv(output / "training.csv", index=False)
    for index, name in enumerate(complete.method.unique()):
        LABELS.setdefault(name, comparison_label(name))
        COLORS.setdefault(name, f"C{index % 10}")
    _curves(
        training,
        {
            "episode_return": "Training return",
            "cumulative_training_cost": "Counted cumulative training cost",
        },
        output,
    )
    pd.DataFrame(diagnostics).to_csv(output / "cpo_critic.csv", index=False)
    pd.DataFrame(controls).to_csv(output / "protected_route.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/ecs/research"))
    inspect(parser.parse_args().root)
