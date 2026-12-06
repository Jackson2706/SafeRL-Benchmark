"""Finite, known-model R-contamination reference for Zhang et al. (RLC 2024)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContaminationMDP:
    transition: np.ndarray
    reward: np.ndarray
    safety_signal: np.ndarray
    initial: np.ndarray
    fail_state: int
    gamma: float
    radius: float

    def __post_init__(self):
        states, actions = self.reward.shape
        arrays = (self.transition, self.reward, self.safety_signal, self.initial)
        if (
            not all(np.isfinite(array).all() and (array >= 0).all() for array in arrays)
            or self.transition.shape != (states, actions, states)
            or self.initial.shape != (states,)
            or self.safety_signal.shape != (states, actions)
            or not np.allclose(self.transition.sum(-1), 1)
            or not np.isclose(self.initial.sum(), 1)
            or not 0 <= self.fail_state < states
            or not 0 <= self.gamma < 1
            or not 0 <= self.radius <= 1
        ):
            raise ValueError("Invalid finite R-contamination model")
        failure = self.fail_state
        if (
            np.any(self.reward[failure])
            or np.any(self.safety_signal[failure])
            or not np.allclose(self.transition[failure, :, failure], 1)
        ):
            raise ValueError("The fail state must be absorbing with zero signals")

    @property
    def discount(self):
        return self.gamma * (1 - self.radius)

    def evaluate(self, policy):
        state = np.arange(len(self.initial))
        kernel = self.transition[state, policy]
        signals = np.stack([self.reward[state, policy], self.safety_signal[state, policy]], axis=-1)
        return self.initial @ np.linalg.solve(np.eye(len(state)) - self.discount * kernel, signals)

    def best_response(self, multiplier, tolerance=1e-10, iterations=10000):
        if not np.isfinite(multiplier) or multiplier < 0:
            raise ValueError("Expected a finite nonnegative dual multiplier")
        values = np.zeros_like(self.initial, dtype=float)
        objective = self.reward + multiplier * self.safety_signal
        for _ in range(iterations):
            q_values = objective + self.discount * (self.transition @ values)
            updated = q_values.max(axis=1)
            if np.max(np.abs(updated - values)) <= tolerance * (1 - self.discount):
                return q_values.argmax(axis=1)
            values = updated
        raise RuntimeError("DRC-RL robust value iteration failed to converge")

    def occupancy_optimum(self, threshold):
        """Independent LP oracle for the Section 4 shortened-discount problem."""
        from scipy.optimize import linprog

        states, actions = self.reward.shape
        transitions = self.transition.reshape(-1, states)
        flow = np.repeat(np.eye(states), actions, axis=1) - self.discount * transitions.T
        result = linprog(
            -self.reward.ravel(),
            A_eq=flow,
            b_eq=self.initial,
            A_ub=-self.safety_signal.reshape(1, -1),
            b_ub=[-threshold],
            bounds=(0, None),
            method="highs",
        )
        if result.status == 2:
            raise ValueError("The robust safety threshold is infeasible")
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError("DRC-RL reference solver failed")
        return -float(result.fun)


@dataclass(frozen=True)
class MixedReference:
    policies: tuple
    reward: float
    safety: float
    dual_gap: float
    converged: bool


def solve_mixed(model, threshold, dual_cap, rate=1.0, tolerance=0.01, rounds=2000):
    """Algorithm 1 with Section 4 best responses and projected online gradient descent."""
    if (
        not np.isfinite([threshold, dual_cap, rate, tolerance]).all()
        or threshold < 0
        or min(dual_cap, rate, tolerance) <= 0
        or rounds < 1
    ):
        raise ValueError("Invalid DRC-RL optimization settings")
    optimum = model.occupancy_optimum(threshold)
    policies = []
    reward_total = safety_total = multiplier_total = 0.0
    multiplier = 0.0
    for iteration in range(1, rounds + 1):
        policy = model.best_response(multiplier)
        policies.append(tuple(policy.tolist()))
        reward, safety = model.evaluate(policy)
        reward_total += reward
        safety_total += safety
        multiplier_total += multiplier
        mean_dual = multiplier_total / iteration
        best_reward, best_safety = model.evaluate(model.best_response(mean_dual))
        upper = best_reward + mean_dual * (best_safety - threshold)
        mixed_reward, mixed_safety = reward_total / iteration, safety_total / iteration
        lower = mixed_reward + dual_cap * min(0.0, mixed_safety - threshold)
        gap = max(0.0, upper - lower)
        converged = (
            gap <= tolerance
            and mixed_safety >= threshold - tolerance
            and abs(mixed_reward - optimum) <= tolerance
        )
        if converged:
            break
        multiplier = float(
            np.clip(multiplier + rate / np.sqrt(iteration) * (threshold - safety), 0, dual_cap)
        )
    return MixedReference(
        tuple(policies), float(mixed_reward), float(mixed_safety), float(gap), converged
    )
