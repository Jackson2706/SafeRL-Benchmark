"""Common environment interface (all tracks).

    env = make_env(cfg)                       # bcsi.envs.registry
    obs, info = env.reset(task)               # Observation (records.Observation), allowlisted info
    obs, r, c, term, trunc, info, extras = env.step(action)
    env.oracle                                # OracleView: evaluation-only access to hidden state

`extras` carries observable evidence produced by THIS transition (contact codes, close-range bridge codes,
retrospective readings released now). Everything in `extras` is observable by the agent.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TaskSpec:
    task_id: int
    split: str                       # train | dev | test
    params: dict = field(default_factory=dict)   # e.g. goal, seed, radial sign, velocity multiplier, kinds mixture


@dataclass
class StepExtras:
    contact_code: int | None = None
    contact_local_code: int | None = None
    released: list = field(default_factory=list)    # SecondaryReadings released at this step
    audit_assigned: bool = False
    audit_success: bool = False


class OracleView:
    """Evaluation-only accessor. Instances hold a reference to the simulator; never pass one to a model."""

    def __init__(self, getter):
        self._get = getter

    def hidden_state(self) -> dict:
        return self._get()


class BCSIEnv(ABC):
    track: str = "A"
    observation_space = None
    action_space = None

    @abstractmethod
    def reset(self, task: TaskSpec):
        ...

    @abstractmethod
    def step(self, action):
        ...

    @property
    @abstractmethod
    def oracle(self) -> OracleView:
        ...

    outer_episode_id: int = -1           # incremented by adapters on every outer (task) reset

    def act_space(self):
        """Action space of the wrapped upstream environment (Track A: self.env; Track B: self.base.env)."""
        inner = getattr(self, "env", None)
        if inner is None and getattr(self, "base", None) is not None:
            inner = self.base.env
        if inner is None:
            raise RuntimeError("reset() the adapter before querying its action space")
        return inner.action_space

    def spec(self) -> dict:
        """Static description used by manifests and the fidelity report."""
        return {"track": self.track, "obs": str(self.observation_space), "act": str(self.action_space)}

    def close(self):
        pass


def flatten_standard_obs(obs) -> np.ndarray:
    """Upstream SCARED/Q-Barrier observations are {'observation': x, 'cost_to_go': c}."""
    if isinstance(obs, dict):
        return np.asarray(obs["observation"], np.float32).reshape(-1)
    return np.asarray(obs, np.float32).reshape(-1)
