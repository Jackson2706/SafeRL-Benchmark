from dataclasses import dataclass
from math import isfinite


from saferl.core.safety_domain import RiskBounds as RiskBounds


@dataclass(frozen=True)
class InteractionConstraint:
    mask: int
    lower: float
    upper: float
    source: str

    def __post_init__(self):
        if (
            self.mask < 0
            or not self.source
            or not (isfinite(self.lower) and isfinite(self.upper) and self.lower <= self.upper)
        ):
            raise ValueError("Invalid interaction assumption or missing source")


def mobius_row(mask, cells=8):
    return [
        (-1) ** (mask.bit_count() - index.bit_count()) if index & mask == index else 0
        for index in range(cells)
    ]


def risk_bounds(
    intervals, targets, structure=(), diagnostics=(), *, tolerance=1e-7, hazard_count=3
):
    """Optimize cell probabilities; apply optional linear Möbius inequalities."""
    if type(hazard_count) is not int or not 1 <= hazard_count <= 10:
        raise ValueError("Dense hazard lattice requires one to ten factors")
    cells = 1 << hazard_count
    if not 0 <= tolerance < 1 or not targets or any(not 0 <= mask < cells for mask in targets):
        raise ValueError("Invalid LP domain or tolerance")
    bounds = [(0.0, 1.0)] * cells
    for mask, (lower, upper) in (*intervals.items(), *diagnostics):
        if not 0 <= mask < cells or not 0 <= lower <= upper <= 1:
            raise ValueError("Invalid evidence risk cell")
        a, b = bounds[mask]
        bounds[mask] = max(a, lower), min(b, upper)
        if bounds[mask][0] > bounds[mask][1]:
            return RiskBounds(0.0, 1.0, "model_conflict")
    # Box-only linear optimization has a closed-form exact solution.
    if not structure:
        return RiskBounds(
            min(bounds[mask][0] for mask in targets), max(bounds[mask][1] for mask in targets)
        )
    import numpy as np

    try:
        from scipy.optimize import linprog
    except ImportError as error:
        raise ValueError("Install the research extra for structural HiGHS optimization") from error

    matrix, rhs = [], []
    for constraint in structure:
        if constraint.mask >= cells:
            raise ValueError("Structural constraint outside the hazard lattice")
        row = np.array(mobius_row(constraint.mask, cells))
        matrix.extend((row, -row))
        rhs.extend((constraint.upper, -constraint.lower))
    lower, upper = 1.0, 0.0
    for mask in targets:
        objective = np.zeros(cells)
        objective[mask] = 1.0
        for sign in (1, -1):
            try:
                solved = linprog(
                    sign * objective, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs"
                )
            except (RuntimeError, ValueError, FloatingPointError):
                return RiskBounds(0.0, 1.0, "solver_failure")
            if not solved.success:
                return RiskBounds(
                    0.0, 1.0, "model_conflict" if solved.status == 2 else "solver_failure"
                )
            if (
                not isfinite(solved.fun)
                or np.any(np.asarray(matrix) @ solved.x > np.asarray(rhs) + tolerance)
                or any(
                    not a - tolerance <= x <= b + tolerance
                    for x, (a, b) in zip(solved.x, bounds, strict=True)
                )
            ):
                return RiskBounds(0.0, 1.0, "solver_failure")
            # A truncated nonpositive multiplier is still dual-feasible after
            # minimizing its residual over the box. Avoid using a primal
            # optimum as a certificate for the opposite bound.
            multipliers = np.minimum(np.asarray(solved.ineqlin.marginals), 0.0)
            if not np.isfinite(multipliers).all():
                return RiskBounds(0.0, 1.0, "solver_failure")
            residual = sign * objective - np.asarray(matrix).T @ multipliers
            box_bound = sum(
                min(weight * a, weight * b) for weight, (a, b) in zip(residual, bounds, strict=True)
            )
            dual = multipliers @ np.asarray(rhs) + box_bound
            margin = tolerance * (1.0 + np.abs(multipliers).sum() + np.abs(residual).sum())
            dual -= margin
            if sign == 1:
                lower = min(lower, max(0.0, dual))
            else:
                upper = max(upper, min(1.0, -dual))
    return RiskBounds(lower, upper) if lower <= upper else RiskBounds(0.0, 1.0, "solver_failure")
