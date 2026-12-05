"""Observation transformations that preserve the two evidence channels."""

from collections import deque
from copy import deepcopy
from dataclasses import replace

from gymnasium import spaces

from saferl.core.base_environment import BaseSafetyEnv


class ObservationHistory(BaseSafetyEnv):
    def __init__(self, environment: BaseSafetyEnv, length: int):
        if length < 1:
            raise ValueError("History length must be positive")
        self.environment = environment
        self.frames = deque(maxlen=length)
        original = environment.get_spec()
        self.spec = replace(
            original,
            observation_space=spaces.Tuple(
                tuple(original.observation_space for _ in range(length))
            ),
        )

    def get_spec(self):
        return self.spec

    def reset(self, *, seed=None, options=None):
        first = self.environment.reset(seed=seed, options=options)
        self.frames.clear()
        self.frames.extend(deepcopy(first) for _ in range(self.frames.maxlen))
        return deepcopy(tuple(self.frames))

    def step(self, action):
        result = self.environment.step(action)
        self.frames.append(deepcopy(result.observation))
        return replace(result, observation=deepcopy(tuple(self.frames)))

    def state_dict(self):
        state = self.environment.state_dict()
        return None if state is None else {"environment": state, "frames": deepcopy(self.frames)}

    def load_state_dict(self, state):
        self.environment.load_state_dict(state["environment"])
        self.frames = deepcopy(state["frames"])

    def close(self):
        self.environment.close()

    def render(self):
        return self.environment.render()
