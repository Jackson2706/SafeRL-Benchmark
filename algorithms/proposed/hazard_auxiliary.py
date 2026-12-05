from dataclasses import replace

import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F

from saferl.algorithms.on_policy.ppo import PPOLagrangian


class HazardAuxiliaryPPO(PPOLagrangian):
    """Demonstration using next-state hazard distance as a training-only target."""

    capabilities = replace(
        PPOLagrangian.capabilities,
        actions=(spaces.Discrete,),
        required_evidence=frozenset({"hazard_distance"}),
    )

    def build_auxiliary(self, width):
        self.distance = self.module("hazard_distance", nn.Linear(width, self.actions.size))

    def auxiliary_loss(self, features, transitions):
        actions = self.actions.encode_batch([t.action for t in transitions], self.device)
        prediction = self.distance(features).gather(1, actions[:, None]).squeeze(1)
        targets = torch.as_tensor(
            [t.training.values["hazard_distance"] for t in transitions],
            device=self.device,
            dtype=torch.float32,
        )
        return self.config.auxiliary_weight * F.smooth_l1_loss(prediction, targets)
