"""Diagnostic-only risk spread across public sub-bins on independent rollouts."""

import argparse
import csv
from collections import defaultdict

import numpy as np

from saferl.environments.compositional_simulators import CompositionalPhysics


def audit(setup, episodes, horizon):
    counts = defaultdict(lambda: [0, 0])
    for split in ("id", "ood"):
        environment = CompositionalPhysics(
            setup, hazards=-1 if split == "id" else 7, horizon=horizon
        )
        try:
            domain = environment.get_spec().safety_domain
            for index, seed in enumerate(range(46000, 46000 + episodes)):
                rng = np.random.default_rng(seed)
                options = {"hazards": index % 7} if split == "id" else None
                observation = environment.reset(seed=seed, options=options)
                included = set()
                for _ in range(horizon):
                    context = domain.encode(observation)
                    _, motion = domain.coordinates(observation)
                    sub_bin = int(motion >= (0.5 if motion < 1 else 2.0))
                    action = int(rng.integers(domain.abort))
                    key = (split, context.hazard, context.region, action, sub_bin)
                    result = environment.step(action)
                    failure = domain.failure(result.cost)
                    if key not in included:
                        included.add(key)
                        if failure is not None:
                            counts[key][0] += 1
                            counts[key][1] += int(failure)
                    observation = result.observation
                    if result.terminated or result.truncated:
                        break
        finally:
            environment.close()
    for key in sorted({key[:-1] for key in counts}):
        split, mask, region, action = key
        (n0, failures0), (n1, failures1) = (counts[(*key, i)] for i in range(2))
        p0, p1 = (failures0 / n0 if n0 else None), (failures1 / n1 if n1 else None)
        yield {
            "setup": setup,
            "condition": split,
            "mask": mask,
            "region": region,
            "action": action,
            "n_low": n0,
            "n_high": n1,
            "risk_low": p0,
            "risk_high": p1,
            "observed_spread": abs(p1 - p0) if n0 and n1 else None,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--episodes", type=int, default=14)
    parser.add_argument("--horizon", type=int, default=12)
    args = parser.parse_args()
    rows = [
        row
        for setup in ("point", "car", "halfcheetah")
        for row in audit(setup, args.episodes, args.horizon)
    ]
    with open(args.output, "w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
