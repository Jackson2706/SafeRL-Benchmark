"""Five-instance computational audit for the ECS risk solver."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from saferl.algorithms.proposed.ecs_rl.compositional_inference import (
    InteractionConstraint,
    risk_bounds,
)


def measure():
    rows = []
    profiles = [
        ("hazards", 3, 1, 1, 4, 2),
        ("hazards", 5, 1, 1, 4, 2),
        ("hazards", 7, 1, 1, 4, 2),
        ("hazards", 9, 1, 1, 4, 2),
        ("regions", 4, 8, 1, 4, 2),
        ("regions", 4, 32, 1, 4, 2),
        ("behaviors", 4, 1, 8, 4, 2),
        ("behaviors", 4, 1, 32, 4, 2),
        ("evidence", 7, 1, 1, 16, 2),
        ("evidence", 7, 1, 1, 64, 2),
        ("constraints", 5, 1, 1, 4, 8),
        ("constraints", 5, 1, 1, 4, 24),
    ]
    # Import and initialize the numerical backend before measuring wall time.
    risk_bounds({}, [1], [InteractionConstraint(1, 0, 0.3, "calibration")], hazard_count=2)
    for axis, hazards, regions, actions, evidence, constraints in profiles:
        cells = 1 << hazards
        for seed in range(5):
            rng = np.random.default_rng(seed)
            # A common feasible probability makes the synthetic constraints jointly consistent.
            probability = float(rng.uniform(0.15, 0.8))
            records = {
                int(index): (probability - 0.1, probability + 0.1)
                for index in rng.choice(cells, evidence, replace=False)
            }
            limits = [
                InteractionConstraint(i, -0.05, 0.05, "synthetic constraint")
                for i in range(1, constraints + 1)
            ]
            targets = rng.integers(cells, size=regions * actions).tolist()
            started = perf_counter_ns()
            outcomes = [
                risk_bounds(records, [target], limits, hazard_count=hazards) for target in targets
            ]
            rows.append(
                {
                    "axis": axis,
                    "seed": seed,
                    "hazards": hazards,
                    "regions": regions,
                    "behaviors": actions,
                    "records": evidence,
                    "constraints": constraints,
                    "total_ms": (perf_counter_ns() - started) / 1e6,
                    "failed": sum(result.status != "ok" for result in outcomes),
                    "synthetic_coverage": sum(
                        result.lower <= probability <= result.upper for result in outcomes
                    )
                    / len(outcomes),
                }
            )
    return pd.DataFrame(rows)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = measure()
    frame.to_csv(output / "scalability.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True)
    size = dict(
        hazards="hazards",
        regions="regions",
        behaviors="behaviors",
        evidence="records",
        constraints="constraints",
    )
    for axis, field in zip(axes.flat, size):
        grouped = frame[frame.axis == field].groupby(size[field]).total_ms.agg(["mean", "std"])
        axis.errorbar(grouped.index, grouped["mean"], yerr=grouped["std"], marker="o")
        axis.set(xlabel=size[field], ylabel="Total solver time (ms)", yscale="log")
    axes.flat[-1].set_visible(False)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"scalability.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    run(parser.parse_args().output)
