"""Generic box-constrained polytope projection used by the scientific shield."""

import numpy as np

from saferl.core.safety_domain import RiskBounds


def project_intervals(box, rows, rhs, targets, tolerance=1e-7):
    box = np.asarray(box, dtype=float)
    if np.any(box[:, 0] > box[:, 1]):
        return RiskBounds(0, 1, "model_conflict")
    if not rows:
        return RiskBounds(float(box[targets, 0].min()), float(box[targets, 1].max()))

    from scipy.optimize import linprog

    matrix, rhs = np.asarray(rows), np.asarray(rhs)
    extrema = [[], []]
    for target in targets:
        unit = np.zeros(len(box))
        unit[target] = 1
        for index, sign in enumerate((1, -1)):
            objective = unit * sign
            try:
                result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=box, method="highs")
            except (RuntimeError, ValueError, FloatingPointError):
                return RiskBounds(0, 1, "solver_failure")
            if not result.success:
                return RiskBounds(
                    0, 1, "model_conflict" if result.status == 2 else "solver_failure"
                )
            multipliers = np.minimum(result.ineqlin.marginals, 0)
            residual = objective - multipliers @ matrix
            bound = multipliers @ rhs + np.minimum(residual * box[:, 0], residual * box[:, 1]).sum()
            margin = tolerance * (1 + np.abs(multipliers).sum() + np.abs(residual).sum())
            if not np.isfinite(bound) or not np.isfinite(margin):
                return RiskBounds(0, 1, "solver_failure")
            extrema[index].append(float(bound - margin))
    lower = max(0.0, min(extrema[0]))
    upper = min(1.0, -min(extrema[1]))
    return RiskBounds(lower, upper) if lower <= upper else RiskBounds(0, 1, "solver_failure")
