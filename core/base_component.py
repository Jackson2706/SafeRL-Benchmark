"""Structural extension interfaces for algorithms with additional learning signals."""

from typing import Any, Protocol

from torch import Tensor

from saferl.core.types import Action, Observation


class WorldModel(Protocol):
    def predict(self, latent: Tensor, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Predict next latent, reward and cost."""


class SafetyRepresentation(Protocol):
    def __call__(self, observation: Tensor) -> Tensor: ...


class UncertaintyEstimator(Protocol):
    def __call__(self, latent: Tensor, action: Tensor) -> Tensor: ...


class AuxiliaryLoss(Protocol):
    def __call__(self, features: Tensor, targets: Any) -> Tensor: ...


class ActionIntervention(Protocol):
    def __call__(self, observation: Observation, proposed_action: Action) -> Action: ...
