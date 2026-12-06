from dataclasses import dataclass
from typing import Protocol

from saferl.core.types import Observation


@dataclass(frozen=True)
class HazardContext:
    region: int
    hazard: int
    severity: int
    plausible: tuple[int, ...]
    can_probe: bool
    diagnostic: int


class ContextEncoder(Protocol):
    def encode(self, observation: Observation) -> HazardContext: ...


class StructuredEncoder:
    def __init__(self, space):
        fields = ("position", "hazards", "plausible", "severity", "probe", "diagnostic")
        if not hasattr(space, "spaces") or not set(fields) <= set(space.spaces):
            raise ValueError("ECS-RL requires structured compositional observations")
        self.space = space

    def encode(self, observation):
        if not self.space.contains(observation):
            raise ValueError("Observation outside the declared compositional space")
        bits = observation["hazards"]
        # Value 2 denotes an uncertain component. Joint support is represented separately.
        known = sum(int(value == 1) << index for index, value in enumerate(bits))
        plausible = tuple(index for index, value in enumerate(observation["plausible"]) if value)
        if not plausible or any(
            any(
                value < 2 and bool(mask & (1 << index)) != bool(value)
                for index, value in enumerate(bits)
            )
            for mask in plausible
        ):
            raise ValueError("Inconsistent joint hazard support")
        return HazardContext(
            int(observation["position"]),
            known,
            int(observation["severity"]),
            plausible,
            bool(observation["probe"]),
            int(observation["diagnostic"]),
        )
