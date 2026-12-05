import re
from importlib.metadata import version

import gymnasium as gym

from saferl.core.base_environment import BaseSafetyEnv
from saferl.core.specifications import EnvironmentSpec
from saferl.core.types import EvaluationEvidence, Step


class GymnasiumEnv(BaseSafetyEnv):
    """Adapter for explicitly unconstrained Gymnasium tasks."""

    def __init__(self, env_id, **kwargs):
        self.env = gym.make(env_id, **kwargs)
        self.spec = self._spec(env_id, version("gymnasium"), "Zero by definition")

    def _spec(self, env_id, package_version, cost):
        horizon = self.env.spec.max_episode_steps
        if horizon is None:
            self.env.close()
            raise ValueError("Benchmark environments require a finite episode horizon")
        return EnvironmentSpec(
            env_id,
            package_version,
            self.env.observation_space,
            self.env.action_space,
            "Raw upstream task reward",
            cost,
            "Native upstream action space",
            horizon,
        )

    def get_spec(self):
        return self.spec

    def reset(self, *, seed=None, options=None):
        observation, _ = self.env.reset(seed=seed, options=options)
        return observation

    def step(self, action):
        observation, reward, terminated, truncated, _ = self.env.step(action)
        return Step(observation, float(reward), 0.0, bool(terminated), bool(truncated))

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class SafetyGymnasiumEnv(GymnasiumEnv):
    def __init__(self, env_id="SafetyPointGoal1-v0", **kwargs):
        import safety_gymnasium

        self.env = safety_gymnasium.make(env_id, **kwargs)
        self.spec = self._spec(env_id, version("safety-gymnasium"), "Raw upstream task cost")
        self._goal_metric = bool(
            re.fullmatch(r"Safety.+(?:Goal|Button|Push)[0-2](?:Vision)?-v[0-9]+", env_id)
        )

    def step(self, action):
        observation, reward, cost, terminated, truncated, info = self.env.step(action)
        success = bool(info.get("goal_met", False)) if self._goal_metric else None
        return Step(
            observation,
            float(reward),
            float(cost),
            bool(terminated),
            bool(truncated),
            evaluation=EvaluationEvidence(success),
        )
