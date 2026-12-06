from dataclasses import dataclass, field

from gymnasium import Space

from saferl.core.safety_domain import SafetyDomain


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    version: str
    observation_space: Space
    action_space: Space
    reward_definition: str
    cost_definition: str
    action_semantics: str
    horizon: int
    cost_dimensions: int = 1
    partial_observability: bool = False
    training_fields: frozenset[str] = frozenset()
    safety_domain: SafetyDomain | None = field(default=None, repr=False, compare=False)
