from abc import ABC, abstractmethod
from typing import Any, Mapping

from saferl.core.specifications import EnvironmentSpec
from saferl.core.types import Action, Observation, Step


class BaseSafetyEnv(ABC):
    @abstractmethod
    def reset(
        self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> Observation: ...

    @abstractmethod
    def step(self, action: Action) -> Step: ...

    @abstractmethod
    def get_spec(self) -> EnvironmentSpec: ...

    def close(self) -> None:
        pass

    def render(self) -> Any:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any] | None:
        return None

    def load_state_dict(self, state: dict[str, Any]) -> None:
        raise NotImplementedError
