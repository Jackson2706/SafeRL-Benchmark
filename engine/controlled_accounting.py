"""Counters for protocol validation of controlled-run artifacts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ControlledAccounting:
    online_pretraining: int
    teacher_generation: int
    meta_support: int
    meta_query: int
    simulator_steps: int
    optimizer_updates: int
    offline_samples: int
    model_transitions: int
    validation_interactions: int
    test_adaptation_interactions: int
    gpu_hours: float

    def validate(self, mode, target):
        from dataclasses import asdict
        from math import isfinite

        counters = asdict(self)
        gpu_hours = counters.pop("gpu_hours")
        if any(type(value) is not int or value < 0 for value in counters.values()) or (
            not isfinite(gpu_hours) or gpu_hours < 0
        ):
            raise ValueError("Accounting requires nonnegative actual counters")
        actual = {
            "online_pretraining": self.online_pretraining,
            "teacher_generation": self.teacher_generation,
            "meta_support_query": self.meta_support + self.meta_query,
        }
        if mode not in actual or target < 1:
            raise ValueError("Unknown accounting mode or invalid decision budget")
        if actual[mode] != target or sum(actual.values()) != target:
            raise ValueError(f"Actual {mode} decisions must match budget {target} exclusively")
        if (
            self.simulator_steps
            < target + self.validation_interactions + self.test_adaptation_interactions
        ):
            raise ValueError("Simulator steps cannot be fewer than accounted environment decisions")
