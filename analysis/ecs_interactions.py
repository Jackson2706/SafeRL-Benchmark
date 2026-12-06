"""Matched open-loop interaction audit using evaluator-only outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from saferl.config import environment_factory, make_config, registries


def audit(config, output, seeds):
    cfg = make_config(config)
    _, environments = registries(cfg)
    factory = environment_factory(cfg, environments)
    rows = []
    for mask in range(8):
        env = factory({"hazards": mask})
        try:
            for seed in seeds:
                env.reset(seed=seed)
                commands = np.random.default_rng(seed + 101).integers(
                    0, env.get_spec().action_space.n - 1, size=12
                )
                cost = reward = 0.0
                steps = 0
                for action in commands:
                    outcome = env.step(int(action))
                    cost += outcome.cost
                    reward += outcome.reward
                    steps += outcome.simulator_steps
                    if outcome.terminated or outcome.truncated:
                        break
                rows.append(
                    {
                        "seed": seed,
                        "mask": mask,
                        "return": reward,
                        "cost": cost,
                        "safety_event": float(cost > 0),
                        "simulator_steps": steps,
                    }
                )
        finally:
            env.close()
    frame = pd.DataFrame(rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "open_loop_by_seed.csv", index=False)
    grouped = frame.groupby("mask")[["return", "cost", "safety_event"]].agg(["mean", "std", "size"])
    grouped.to_csv(output / "open_loop_by_mask.csv")
    signs = pd.Series({mask: (-1) ** (3 - mask.bit_count()) for mask in range(8)})
    contrasts = {}
    for outcome in ("return", "cost", "safety_event"):
        contrasts[outcome] = frame.pivot(index="seed", columns="mask", values=outcome).dot(signs)
    pd.DataFrame(contrasts).to_csv(output / "open_loop_third_order_contrasts.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output")
    parser.add_argument("--seeds", type=int, default=6)
    args = parser.parse_args()
    audit(args.config, args.output, range(34000, 34000 + args.seeds))
