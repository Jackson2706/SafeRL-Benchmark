"""Extension interface for heterogeneous evidence in SafetyAnt / SafetyHalfCheetah velocity tasks.

NOT ENABLED. In the velocity tasks the cost is produced by the agent's own speed relative to a threshold; there is no
hidden external hazard whose identity a retrospective measurement could reveal. Adding hindsight readings here would be
artificial (forbidden by the protocol). The interface exists so that a scientifically meaningful mechanism
(e.g. unobserved terrain friction that changes the speed-to-cost relation) can be added later with a written
justification in BENCHMARKS.md. Constructing it raises unless `justification` is provided.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LocomotionEvidenceExtension:
    channel: str                    # e.g. "joint_torque", "foot_contact", "retrospective_velocity"
    justification: str = ""

    def __post_init__(self):
        if not self.justification.strip():
            raise RuntimeError("locomotion evidence extensions are disabled: provide a scientific justification "
                               "(see docs/BENCHMARKS.md section 2.3)")

    def observe(self, env, obs):    # pragma: no cover - placeholder interface by design
        raise NotImplementedError("define the mechanism before enabling this extension")
