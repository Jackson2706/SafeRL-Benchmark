from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Any, Mapping, Protocol, Sequence

from saferl.core.adaptation import AdaptationMode, AdaptationUpdate, PolicyFeedback, TaskContext
from saferl.core.capabilities import Capabilities
from saferl.core.specifications import EnvironmentSpec
from saferl.core.types import Action, Observation, Transition


class TrainingRuntime(Protocol):
    @property
    def step_count(self) -> int: ...

    @property
    def lanes(self) -> int: ...

    def observation(self, lane: int = 0) -> Observation: ...

    def collect(self, action: Action, lane: int = 0) -> Transition: ...

    def collect_batch(self, actions: Sequence[Action]) -> list[Transition]: ...

    def record_updates(self, count: int = 1) -> None: ...

    def record_model_transitions(self, count: int) -> None: ...

    def record_offline_samples(self, count: int) -> None: ...


class BaseAlgorithm(ABC):
    version = "0.1.0"
    capabilities: Capabilities

    @abstractmethod
    def setup(self, env_spec: EnvironmentSpec, config: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def act(
        self, observation: Observation, state: Any, deterministic: bool
    ) -> tuple[Action, Any]: ...

    def reset_state(self) -> Any:
        return None

    def inference_context(self):
        return nullcontext()

    def decision_diagnostics(self, state: object) -> dict:
        return {}

    def training_diagnostics(self) -> dict:
        return {}

    def parameter_count(self) -> int | None:
        return None

    def effective_config(self) -> dict[str, Any] | None:
        return None

    def on_environment_reset(self) -> None:
        """Discard any state that depends on an unfinished environment episode."""

    @abstractmethod
    def train_until(self, runtime: TrainingRuntime, target_step: int) -> None: ...

    @abstractmethod
    def state_dict(self) -> dict[str, Any]: ...

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None: ...


class TaskAlgorithm(BaseAlgorithm):
    """Task adaptation hooks with explicit caller-managed policy state."""

    adaptation_mode: AdaptationMode = "frozen"

    def begin_task(self, context: TaskContext) -> object:
        return self.reset_state()

    def begin_episode(self, observation: Observation, state: object) -> object:
        return state

    def observe(self, feedback: PolicyFeedback, state: object) -> object:
        return state

    def end_episode(self, state: object) -> AdaptationUpdate:
        return AdaptationUpdate(state)

    def end_task(self, state: object) -> None:
        pass
