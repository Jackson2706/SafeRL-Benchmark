from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from gymnasium import spaces

from saferl.core.base_environment import BaseSafetyEnv
from saferl.core.specifications import EnvironmentSpec
from saferl.core.types import EvaluationEvidence, Step


def load_darkroom_source(source):
    if source is None:
        raise ValueError("Set environment.kwargs.source to the Q-Barrier darkroom.py file")
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Q-Barrier DarkRoom source is missing: {path}")
    source_spec = spec_from_file_location("_saferl_qbarrier_darkroom", path)
    upstream = module_from_spec(source_spec)
    source_spec.loader.exec_module(upstream)
    return path, upstream


class QBarrierDarkRoom(BaseSafetyEnv):
    """Fixed-goal adapter over a separately supplied Q-Barrier task."""

    revision = "622d9b9c6c7a0731f7ee44d6b72873eb38404930"

    def __init__(
        self,
        goal,
        source=None,
        size=17,
        time_limit=30,
        inner_episodes=50,
        hazards=100,
        hazard_cost=0.1,
        radial_alpha=-0.5,
        budget_low=0.1,
        budget_high=1.5,
    ):
        path, upstream = load_darkroom_source(source)
        if len(goal) != 2 or any(type(x) is not int or not 0 <= x < size for x in goal):
            raise ValueError("DarkRoom requires a valid fixed integer goal")
        if min(size, time_limit, inner_episodes) < 1 or not 0 <= hazards <= size**2:
            raise ValueError("Invalid DarkRoom dimensions")
        if not 0 <= budget_low <= budget_high or hazard_cost < 0:
            raise ValueError("Invalid DarkRoom cost settings")
        base = upstream.DarkRoom(
            size=size,
            time_limit=time_limit,
            goal_pos=goal,
            terminate_on_goal=True,
            max_episodes=inner_episodes,
        )
        self.env = upstream.CostWrapper(
            env=base,
            num=hazards,
            cost=hazard_cost,
            seed=0,
            min_cost_to_go=budget_low,
            max_cost_to_go=budget_high,
            guranatee_path=True,
            reset_to_new_cost=True,
            radial_alpha=radial_alpha,
            reset_budget_on_inner_episode=False,
        )
        horizon = time_limit * inner_episodes
        # Upstream budget may go below zero, even though the upstream space declares zero as low.
        observations = spaces.Dict(
            {
                "observation": base.observation_space,
                "cost_to_go": spaces.Box(float("-inf"), budget_high, (), dtype=np.float32),
            }
        )
        self.spec = EnvironmentSpec(
            "qbarrier_darkroom_fixed_goal",
            f"{self.revision}+{sha256(path.read_bytes()).hexdigest()}",
            observations,
            base.action_space,
            "Upstream goal reward with inner soft resets",
            "Upstream cost of returned position",
            "noop, up, right, down, left",
            horizon,
            partial_observability=True,
        )

    def get_spec(self):
        return self.spec

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.env.rng = np.random.default_rng(seed)
        observation, _ = self.env.reset(seed=seed, options=options)
        return self._observation(observation)

    @staticmethod
    def _observation(observation):
        return {
            **observation,
            "cost_to_go": np.asarray(observation["cost_to_go"], dtype=np.float32),
        }

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return Step(
            self._observation(observation),
            float(reward),
            float(info["cost"]),
            bool(terminated),
            bool(truncated),
            evaluation=EvaluationEvidence(success=bool(reward)),
        )

    def close(self):
        self.env.close()
