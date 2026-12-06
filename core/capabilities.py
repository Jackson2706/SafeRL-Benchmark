from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from saferl.core.specifications import EnvironmentSpec


@dataclass(frozen=True)
class Capabilities:
    actions: tuple[type[spaces.Space], ...]
    paradigms: frozenset[str]
    recurrent: bool = False
    cost_dimensions: frozenset[int] = frozenset({1})
    required_evidence: frozenset[str] = frozenset()
    requires_flattenable_observation: bool = True
    vectorized: bool = False
    task_aware: bool = False
    cross_episode_context: bool = False
    online_pretraining: bool = False
    offline_pretraining: bool = False
    meta_training: bool = False
    frozen_adaptation: bool = False
    gradient_adaptation: bool = False
    budget_conditioning: bool = False
    sequence_learning: bool = False
    shielding: bool = False

    def validate(self, spec: EnvironmentSpec, evidence: tuple[str, ...], lanes: int = 1) -> None:
        if not isinstance(spec.action_space, self.actions):
            allowed = ", ".join(action.__name__ for action in self.actions)
            raise ValueError(f"{spec.name} uses {spec.action_space}; supported actions: {allowed}")
        if isinstance(spec.action_space, spaces.Box):
            space = spec.action_space
            if not np.issubdtype(space.dtype, np.floating) or not np.all(
                np.isfinite(space.low) & np.isfinite(space.high) & (space.high > space.low)
            ):
                raise ValueError("Continuous actions require finite, nondegenerate floating bounds")
        if self.requires_flattenable_observation and not spec.observation_space.is_np_flattenable:
            raise ValueError("This algorithm requires a flattenable observation space")
        if spec.cost_dimensions not in self.cost_dimensions:
            raise ValueError(f"Unsupported cost dimensions: {spec.cost_dimensions}")
        if lanes > 1 and not self.vectorized:
            raise ValueError("This algorithm requires a single training lane")
        enabled = frozenset(evidence)
        if not self.required_evidence <= enabled <= spec.training_fields:
            raise ValueError(
                f"Invalid training evidence: enabled={enabled}, "
                f"required={self.required_evidence}, available={spec.training_fields}"
            )
