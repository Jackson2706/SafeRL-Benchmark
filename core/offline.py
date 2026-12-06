from abc import abstractmethod
from typing import Mapping, Protocol, Sequence

from saferl.core.base_algorithm import TaskAlgorithm, TrainingRuntime


class OfflineClock(Protocol):
    def record_updates(self, count: int = 1) -> None: ...

    def record_offline_samples(self, count: int) -> None: ...


class OfflineTaskAlgorithm(TaskAlgorithm):
    @abstractmethod
    def offline_update(self, windows: Sequence[Sequence[Mapping | None]], runtime: OfflineClock):
        """Apply one optimizer update using the supplied causal windows."""

    def train_until(self, runtime: TrainingRuntime, target_step: int) -> None:
        raise ValueError("This method uses offline optimizer steps. Use train-offline.")
