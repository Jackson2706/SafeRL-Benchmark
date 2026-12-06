from dataclasses import dataclass
from typing import Literal

from saferl.core.types import Action, Cost, Observation


@dataclass(frozen=True)
class FeedbackAccess:
    reward: bool = False
    cost: bool = False
    raw_reward: bool = False


@dataclass(frozen=True)
class AdaptationProtocol:
    episodes: int
    steps_per_task: int
    feedback: FeedbackAccess = FeedbackAccess()
    deterministic: bool = True
    budget_tolerance: float = 0.0

    def __post_init__(self):
        if self.episodes < 1 or self.steps_per_task < 1:
            raise ValueError("Adaptation requires positive episode and interaction allowances")


@dataclass(frozen=True)
class TaskContext:
    """Authorized context shared with the policy."""

    episodes: int


@dataclass(frozen=True)
class PolicyFeedback:
    observation: Observation
    action: Action
    reward: float | None
    cost: Cost | None
    next_observation: Observation | None
    episode_end: bool
    task_end: bool
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class AdaptationUpdate:
    state: object
    gradient_updates: int = 0

    def __post_init__(self):
        if type(self.gradient_updates) is not int or self.gradient_updates < 0:
            raise ValueError("Adaptation updates must be a nonnegative integer")


AdaptationMode = Literal["frozen", "gradient"]
