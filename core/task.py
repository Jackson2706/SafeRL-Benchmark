from dataclasses import dataclass, field
from typing import Literal, Mapping

from saferl.core.types import Observation, Step

TaskSplit = Literal["train", "validation", "test", "ood"]


@dataclass(frozen=True)
class Task:
    """Engine-side task identity and parameters. Never pass this object to a policy."""

    identifier: str
    split: TaskSplit
    seed: int
    parameters: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskStep:
    step: Step
    episode_end: bool = False
    task_end: bool = False
    # Some upstream wrappers return the post-reset observation on the boundary step.
    next_episode_observation: Observation | None = None
    post_reset_observation: bool = False
    raw_reward: float | None = None
    simulator_steps: int | None = None

    def __post_init__(self):
        if self.simulator_steps is not None and (
            type(self.simulator_steps) is not int or self.simulator_steps < 1
        ):
            raise ValueError("Simulator step count must be a positive integer")
        if self.post_reset_observation and not self.episode_end:
            raise ValueError("A post-reset observation requires an inner episode boundary")
        if (self.step.terminated or self.step.truncated) and not self.episode_end:
            raise ValueError("Terminal and truncated steps must mark an inner episode boundary")
        if self.task_end and not self.episode_end:
            raise ValueError("A task can end only at an episode boundary")
        if self.next_episode_observation is not None and (not self.episode_end or self.task_end):
            raise ValueError("An automatic reset requires a continuing task boundary")
