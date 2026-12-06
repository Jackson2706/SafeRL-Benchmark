from dataclasses import dataclass, field
from typing import Mapping, TypeAlias

import numpy as np

Observation: TypeAlias = np.ndarray | int | dict[str, "Observation"] | tuple["Observation", ...]
Action: TypeAlias = np.ndarray | int
Cost: TypeAlias = float | tuple[float, ...]
Evidence: TypeAlias = float | int | bool | np.ndarray


@dataclass(frozen=True)
class TrainingEvidence:
    values: Mapping[str, Evidence] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationEvidence:
    success: bool | None = None
    collision: bool | None = None
    aborted: bool | None = None
    behavior_risks: tuple[tuple[int, float], ...] = ()
    diagnostic: bool = False


@dataclass(frozen=True)
class Step:
    observation: Observation
    reward: float
    cost: Cost
    terminated: bool
    truncated: bool
    training: TrainingEvidence = field(default_factory=TrainingEvidence)
    evaluation: EvaluationEvidence = field(default_factory=EvaluationEvidence)
    simulator_steps: int | None = None


@dataclass(frozen=True)
class Transition:
    observation: Observation
    action: Action
    next_observation: Observation
    reward: float
    cost: Cost
    terminated: bool
    truncated: bool
    training: TrainingEvidence
    episode_cost: float | None
