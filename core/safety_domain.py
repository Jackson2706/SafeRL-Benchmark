"""Public compositional safety types shared by environment and policy implementations."""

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


@dataclass(frozen=True)
class RiskBounds:
    lower: float
    upper: float
    status: str = "ok"

    def __post_init__(self):
        if not 0 <= self.lower <= self.upper <= 1:
            raise ValueError("Risk bounds must be ordered probabilities")


@dataclass(frozen=True)
class Diagnostic:
    behavior: int
    target: int
    risk: RiskBounds
    cost: float
    outcomes: tuple[tuple[int, tuple[float, float], float], ...]


class ContextEncoder(Protocol):
    def encode(self, observation: Observation) -> HazardContext: ...


class SafetyDomain(Protocol):
    """Exposes authorized priors only; abort ends the task without further safety exposure."""

    hazard_count: int
    regions: int
    severity_levels: int
    abort: int
    held_out: frozenset[int]

    def encoder(self, space) -> ContextEncoder: ...
    def candidates(self, context: HazardContext) -> tuple[int, ...]: ...
    def risk_priors(self, context, action) -> tuple[tuple[int, tuple[float, float]], ...]: ...
    def diagnostics(self, context) -> tuple[Diagnostic, ...]: ...
    def diagnostic_focus(self, context) -> int | None: ...
    def failure(self, cost) -> bool | None: ...
