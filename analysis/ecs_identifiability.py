"""Sample lower-order observations and retain the population identified set."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from saferl.algorithms.proposed.ecs_rl.compositional_inference import (
    InteractionConstraint,
    risk_bounds,
)
from saferl.algorithms.proposed.ecs_rl.knowledge_bank import EvidenceRecord
from saferl.environments.compositional_gridworld import LOWER_RISKS, TRIPLE_RISKS


def records():
    rng = np.random.default_rng(9211)
    counts = (10, 100, 1000, 10000, 100000)
    truths = dict(enumerate(LOWER_RISKS))
    exact = {mask: (risk, risk) for mask, risk in truths.items()}
    structures = {
        "unrestricted": (),
        "bounded_positive": (InteractionConstraint(7, 0, 0.20, "positive-world fixture prior"),),
        "additive": tuple(
            InteractionConstraint(mask, 0, 0, "additive fixture assumption")
            for mask in (3, 5, 6, 7)
        ),
    }
    rows = []
    for trial in range(32):
        failures = np.zeros(7, dtype=int)
        previous_n = 0
        for n in counts:
            failures += rng.binomial(n - previous_n, LOWER_RISKS)
            previous_n = n
            empirical = {
                mask: EvidenceRecord(n, int(k)).bounds(0.05, 7) for mask, k in enumerate(failures)
            }
            observed_width = np.mean([upper - lower for lower, upper in empirical.values()])
            for mode, constraints in structures.items():
                structural = risk_bounds(exact, [7], constraints)
                statistical = risk_bounds(empirical, [7], constraints)
                for world, risk in TRIPLE_RISKS.items():
                    valid = statistical.status == "ok"
                    certified = valid and statistical.upper <= 0.10
                    rows.append(
                        {
                            "trial": trial,
                            "trials_per_cell": n,
                            "world": world,
                            "assumption": mode,
                            "observed_width": observed_width,
                            "identified_set_width": structural.upper - structural.lower,
                            "abc_lower": statistical.lower,
                            "abc_upper": statistical.upper,
                            "abc_width": statistical.upper - statistical.lower,
                            "statistical_excess_width": max(
                                0,
                                statistical.upper
                                - statistical.lower
                                - structural.upper
                                + structural.lower,
                            ),
                            "coverage": statistical.lower <= risk <= statistical.upper
                            if valid
                            else None,
                            "false_certification": risk > 0.10 if certified else None,
                            "status": statistical.status,
                        }
                    )
    return pd.DataFrame(rows)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = records()
    frame.to_csv(output / "trials.csv", index=False)
    names = [
        "observed_width",
        "identified_set_width",
        "abc_width",
        "statistical_excess_width",
        "coverage",
        "false_certification",
    ]
    stats = frame.groupby(["assumption", "world", "trials_per_cell"])[names].mean()
    stats.to_csv(output / "summary.csv")
    fig, ax = plt.subplots(layout="constrained")
    for label, group in stats.reset_index().query("world == 'positive'").groupby("assumption"):
        ax.plot(group.trials_per_cell, group.abc_width, label=f"ABC {label}")
        ax.plot(group.trials_per_cell, group.identified_set_width, linestyle=":", alpha=0.65)
    seen = stats.loc[("unrestricted", "positive")].observed_width
    ax.plot(seen.index, seen, "k--", label="Observed mean width")
    ax.set(
        xscale="log",
        xlabel="Sampled Bernoulli outcomes per lower-order cell",
        ylabel="Risk interval width",
    )
    ax.legend(fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"identifiability.{extension}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    run(parser.parse_args().output)
