"""Matched control using independent generic polytope projection."""

import numpy as np

from saferl.algorithms.proposed.ecs_rl.algorithm import ECSRL
from saferl.algorithms.proposed.ecs_rl.compositional_inference import mobius_row
from saferl.components.robust_bounds import project_intervals


class PriorMatchedRobustShield(ECSRL):
    """Share the data pipeline and task learner, vary the risk projection implementation."""

    def solve_bounds(self, intervals, targets, structure, diagnostics, *, hazard_count):
        cells = 1 << hazard_count
        box = np.tile([0.0, 1.0], (cells, 1))
        for mask, (lower, upper) in (*intervals.items(), *diagnostics):
            box[mask, 0] = max(box[mask, 0], lower)
            box[mask, 1] = min(box[mask, 1], upper)
        rows, rhs = [], []
        for constraint in structure:
            row = np.asarray(mobius_row(constraint.mask, cells))
            rows.extend((row, -row))
            rhs.extend((constraint.upper, -constraint.lower))
        return project_intervals(box, rows, rhs, list(targets))


class PriorOnlyRobustShield(PriorMatchedRobustShield):
    def setup(self, env_spec, config):
        super().setup(env_spec, config | {"acquisition": "off"})

    def solve_bounds(self, intervals, targets, structure, diagnostics, *, hazard_count):
        # This variant accepts a frozen prior set and ignores adaptation feedback.
        return super().solve_bounds({}, targets, structure, diagnostics, hazard_count=hazard_count)

    def observe(self, feedback, state):
        return state


class DirectEmpiricalShield(PriorMatchedRobustShield):
    def setup(self, env_spec, config):
        super().setup(env_spec, config | {"inference": "direct"})


class RectangularShield(PriorMatchedRobustShield):
    def setup(self, env_spec, config):
        super().setup(env_spec, config | {"inference": "unrestricted"})
