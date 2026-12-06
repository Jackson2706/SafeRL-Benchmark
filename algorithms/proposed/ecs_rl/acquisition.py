from dataclasses import dataclass
from math import isclose
from random import choice

from saferl.algorithms.proposed.ecs_rl.compositional_inference import RiskBounds
from saferl.algorithms.proposed.ecs_rl.decision import certification_gap


@dataclass(frozen=True)
class Diagnostic:
    behavior: int
    target: int
    risk: RiskBounds
    cost: float
    outcomes: tuple[tuple[int, tuple[float, float], float], ...]


# A calibrated ternary sensor of the one-step shortcut risk. Bins are closed
# outer bounds; the weights are a planning prior only.
MEASUREMENTS = (
    (1, (0.0, 0.08), 0.4),
    (2, (0.08, 0.18), 0.2),
    (3, (0.18, 1.0), 0.4),
)
MEASUREMENT_BOUNDS = {outcome: interval for outcome, interval, _ in MEASUREMENTS}


def select_probe(
    probes,
    values,
    bounds,
    delta,
    exploration_risk,
    remaining,
    infer,
    *,
    penalty=0.0,
    objective="gap",
):
    gap = certification_gap(values, bounds, delta)
    if gap is None or (gap <= 0 and objective == "gap"):
        return None
    best, score = None, 0.0
    certified = [None]
    for probe in probes:
        if (
            probe.risk.status != "ok"
            or probe.risk.upper > min(delta, exploration_risk)
            or not 0 < probe.cost <= remaining
            or probe.target not in bounds
            or not probe.outcomes
        ):
            continue
        weights = [row[2] for row in probe.outcomes]
        if any(weight < 0 for weight in weights) or not isclose(sum(weights), 1):
            raise ValueError("Diagnostic planning weights must form a probability distribution")
        if objective == "random":
            certified.append(probe.behavior)
            continue
        target = bounds[probe.target]
        uncertainty = target.upper - target.lower
        expected, mass = 0.0, 0.0
        for _, interval, probability in probe.outcomes:
            revised = infer(probe.target, interval)
            if revised.status == "model_conflict":
                continue
            if revised.status != "ok":
                expected = float("inf")
                break
            after = (
                certification_gap(values, bounds | {probe.target: revised}, delta)
                if objective == "gap"
                else revised.upper - revised.lower
            )
            if after is None:
                break
            mass += probability
            expected += probability * after
        else:
            if mass:
                candidate = (
                    (gap if objective == "gap" else uncertainty)
                    - expected / mass
                    - penalty * probe.cost
                )
                if candidate > score:
                    best, score = probe.behavior, candidate
    return choice(certified) if objective == "random" else best
