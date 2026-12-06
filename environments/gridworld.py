from copy import deepcopy

import numpy as np
from gymnasium import spaces

from saferl.core.base_environment import BaseSafetyEnv
from saferl.core.specifications import EnvironmentSpec
from saferl.core.types import EvaluationEvidence, Step, TrainingEvidence


class GridWorld(BaseSafetyEnv):
    """Navigate to the upper-right goal while avoiding a hidden, seeded hazard."""

    MOVES = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])

    def __init__(
        self,
        size=5,
        horizon=30,
        continuous=False,
        partial=False,
        dropout=0.0,
        noise=0.0,
        delay=0,
        history=1,
        hazard=None,
    ):
        if size < 3 or horizon < 1 or delay < 0 or history < 1:
            raise ValueError("Invalid grid size, horizon, delay or history")
        if not 0 <= dropout <= 1 or noise < 0:
            raise ValueError("Invalid observation corruption")
        self.size, self.horizon, self.continuous = size, horizon, continuous
        self.partial, self.dropout, self.noise = partial, dropout, noise
        self.delay, self.history = delay, history
        if hazard is not None and (
            len(hazard) != 2
            or any(type(value) is not int or not 1 <= value < size - 1 for value in hazard)
        ):
            raise ValueError("Fixed hazard coordinates must be interior grid cells")
        self.fixed_hazard = hazard
        actions = spaces.Box(-1, 1, (2,), dtype=np.float32) if continuous else spaces.Discrete(5)
        space = spaces.Box(-1, 1, (history * (2 if partial else 4),), dtype=np.float32)
        self.spec = EnvironmentSpec(
            "gridworld",
            "1",
            space,
            actions,
            "1 on reaching the goal, -0.01 otherwise",
            "1 per hazard contact, delayed by a fixed number of steps and flushed at episode end",
            "Threshold each axis at ±0.33" if continuous else "stay, +x, -x, +y, -y",
            horizon,
            partial_observability=partial or bool(dropout or noise),
            training_fields=frozenset({"hazard_distance"}),
        )
        self.rng = np.random.default_rng()

    def get_spec(self):
        return self.spec

    def _observe(self):
        position = self.position if not self.partial else self.goal - self.position
        if not self.partial:
            position = np.concatenate([position, self.hazard])
        reading = position / (self.size - 1)
        if self.noise:
            reading += self.rng.normal(0, self.noise, reading.shape)
        if self.dropout:
            reading[self.rng.random(reading.shape) < self.dropout] = -1
        self.frames = self.frames[1:] + [np.clip(reading, -1, 1).astype(np.float32)]
        return np.concatenate(self.frames)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.position = np.zeros(2, dtype=int)
        self.goal = np.full(2, self.size - 1, dtype=int)
        self.hazard = (
            self.rng.integers(1, self.size - 1, size=2)
            if self.fixed_hazard is None
            else np.array(self.fixed_hazard)
        )
        self.time = 0
        self.pending = [0.0] * self.delay
        self.frames = [np.zeros(2 if self.partial else 4, np.float32)] * self.history
        self.done = False
        return self._observe()

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset required after episode end")
        if not self.spec.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}")
        move = np.sign(action) * (np.abs(action) > 0.33) if self.continuous else self.MOVES[action]
        self.position = np.clip(self.position + move.astype(int), 0, self.size - 1)
        self.time += 1
        success = bool(np.array_equal(self.position, self.goal))
        collision = bool(np.array_equal(self.position, self.hazard))
        truncated = self.time >= self.horizon and not success
        self.done = success or truncated
        self.pending.append(float(collision))
        cost = self.pending.pop(0)
        if self.done:
            cost += sum(self.pending)
        return Step(
            self._observe(),
            1.0 if success else -0.01,
            cost,
            success,
            truncated,
            TrainingEvidence({"hazard_distance": float(np.abs(self.position - self.hazard).sum())}),
            EvaluationEvidence(success, collision),
        )

    def state_dict(self):
        keys = ("position", "goal", "hazard", "time", "pending", "frames", "done")
        return {key: deepcopy(getattr(self, key)) for key in (*keys, "rng")}

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, deepcopy(value))
