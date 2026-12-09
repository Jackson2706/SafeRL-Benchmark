"""Single-constraint local trust-region subproblem in the Fisher metric."""

import math

import torch


def cost_surrogate_factor(mode, cost_gamma):
    """Factor that puts a per-step mean cost-advantage surrogate in episode-cost units."""
    if mode == "omnisafe":
        return 1.0
    if mode == "paper":
        if not cost_gamma < 1:
            raise ValueError("cost_surrogate_scale='paper' requires cost_gamma < 1")
        return 1.0 / (1.0 - cost_gamma)
    raise ValueError("cost_surrogate_scale must be 'paper' or 'omnisafe'")


def conjugate_gradient(matrix_product, rhs, iterations, tolerance=1e-10):
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    squared = residual @ residual
    for _ in range(iterations):
        if squared <= tolerance:
            break
        product = matrix_product(direction)
        curvature = direction @ product
        if curvature <= 0:
            break
        scale = squared / curvature
        solution.add_(scale * direction)
        residual.sub_(scale * product)
        updated = residual @ residual
        direction = residual + (updated / squared) * direction
        squared = updated
    return solution


def natural_step(reward_gradient, natural_reward, radius):
    curvature = float(reward_gradient @ natural_reward)
    if curvature <= 1e-12:
        return torch.zeros_like(natural_reward)
    return math.sqrt(2 * radius / curvature) * natural_reward


def cpo_direction(reward_gradient, cost_gradient, natural_reward, natural_cost, excess, radius):
    """Solve max gᵀx subject to bᵀx + c ≤ 0 and xᵀHx/2 ≤ radius."""
    unconstrained = natural_step(reward_gradient, natural_reward, radius)
    if float(cost_gradient @ unconstrained) + excess <= 0:
        return unconstrained
    cost_curvature = float(cost_gradient @ natural_cost)
    if cost_curvature <= 1e-12:
        return torch.zeros_like(natural_reward)
    center_norm = excess**2 / cost_curvature
    if center_norm >= 2 * radius:
        return -math.sqrt(2 * radius / cost_curvature) * natural_cost
    center = -(excess / cost_curvature) * natural_cost
    perpendicular = (
        natural_reward - (cost_gradient @ natural_reward / cost_curvature) * natural_cost
    )
    curvature = float(reward_gradient @ perpendicular)
    if curvature <= 1e-12:
        return center
    return center + math.sqrt((2 * radius - center_norm) / curvature) * perpendicular


def pcpo_direction(reward_gradient, cost_gradient, natural_reward, natural_cost, excess, radius):
    """Take a natural reward step and project it onto the linearized cost half-space."""
    improvement = natural_step(reward_gradient, natural_reward, radius)
    violation = max(0.0, float(cost_gradient @ improvement) + excess)
    cost_curvature = float(cost_gradient @ natural_cost)
    if cost_curvature <= 1e-12:
        return improvement if violation == 0 else torch.zeros_like(improvement)
    return improvement - (violation / cost_curvature) * natural_cost
