from dataclasses import dataclass

import numpy as np
import torch
from gymnasium import spaces
from torch.distributions import Categorical, Normal, kl_divergence

from saferl.algorithms.on_policy.ppo import PPO, PPOConfig, PPOLagrangian
from saferl.components.trust_region import cost_surrogate_factor
from saferl.core.capabilities import Capabilities


@dataclass
class P3OConfig(PPOConfig):
    kappa: float = 10.0
    clip_cost_surrogate: bool = True
    reward_update_before_cost_estimate: bool = False
    # "paper": excess term (1 - cost_gamma)(J_C - d) as in P3O Eq. 7; "omnisafe": unscaled J_C - d.
    cost_surrogate_scale: str = "paper"


class P3O(PPO):
    constrained = True
    defaults = P3OConfig

    def build_multiplier(self):
        if self.config.kappa <= 0:
            raise ValueError("P3O kappa must be positive")
        self.excess_scale = 1.0 / cost_surrogate_factor(
            self.config.cost_surrogate_scale, self.config.cost_gamma
        )
        self.episode_cost_estimate = None
        return None

    def prepare_policy_update(self, observations, transitions):
        costs = [t.episode_cost for t in transitions if t.episode_cost is not None]
        if costs:
            self.episode_cost_estimate = float(np.mean(costs))
        if self.episode_cost_estimate is None:
            return None
        return self.excess_scale * (self.episode_cost_estimate - self.config.cost_limit)

    def policy_loss(self, distribution, ratio, reward_advantage, cost_advantage, context, indices):
        reward_loss = super().policy_loss(
            distribution, ratio, reward_advantage, cost_advantage, context, indices
        )
        if context is None:
            return (
                reward_loss if self.config.reward_update_before_cost_estimate else reward_loss * 0
            )
        cost_surrogate = ratio * cost_advantage
        if self.config.clip_cost_surrogate:
            clipped = ratio.clamp(1 - self.config.clip, 1 + self.config.clip)
            cost_surrogate = torch.maximum(cost_surrogate, clipped * cost_advantage)
        cost_surrogate = cost_surrogate.mean()
        return reward_loss + self.config.kappa * (cost_surrogate + context).relu()

    def state_dict(self):
        return {**super().state_dict(), "episode_cost_estimate": self.episode_cost_estimate}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.episode_cost_estimate = state["episode_cost_estimate"]


@dataclass
class FOCOPSConfig(PPOConfig):
    temperature: float = 1.5
    kl_mask: float = 0.02
    target_kl: float = 0.02
    normalize_lagrangian: bool = False
    consistent_kl_direction: bool = True


class FOCOPS(PPOLagrangian):
    defaults = FOCOPSConfig
    capabilities = Capabilities((spaces.Box,), frozenset({"on_policy"}))

    def setup(self, env_spec, config):
        super().setup(env_spec, config)
        if min(self.config.temperature, self.config.kl_mask, self.config.target_kl) <= 0:
            raise ValueError("FOCOPS temperature and KL limits must be positive")
        if self.config.entropy_weight:
            raise ValueError("FOCOPS applies only its masked policy-space objective")

    def predict_values(self, observations, features):
        # Critic gradients through the shared encoder would bypass the actor's KL mask.
        return self.values(features.detach())

    @torch.no_grad()
    def prepare_policy_update(self, observations, transitions):
        super().prepare_policy_update(observations, transitions)
        return self.distribution(self.encoder(observations))

    def policy_loss(self, distribution, ratio, reward_advantage, cost_advantage, context, indices):
        old = self.old_batch(context, indices)
        divergence = self.policy_kl(distribution, old)
        penalty = self.multiplier.value
        advantage = reward_advantage - penalty * cost_advantage
        if self.config.normalize_lagrangian:
            advantage = advantage / (1 + penalty)
        return (divergence - ratio * advantage / self.config.temperature) * (
            divergence.detach() <= self.config.kl_mask
        )

    @staticmethod
    def old_batch(context, indices):
        return Normal(context.mean[indices], context.stddev.expand_as(context.mean)[indices])

    @staticmethod
    def policy_kl(left, right):
        return kl_divergence(left, right).sum(-1)

    @torch.no_grad()
    def stop_policy_update(self, observations, context):
        current = self.distribution(self.encoder(observations))
        left, right = (
            (current, context) if self.config.consistent_kl_direction else (context, current)
        )
        return bool(self.policy_kl(left, right).mean() > self.config.target_kl)


class CategoricalFOCOPS(FOCOPS):
    """Use exact categorical KL with the existing policy-space update."""

    capabilities = Capabilities((spaces.Discrete,), frozenset({"on_policy"}))

    @staticmethod
    def old_batch(context, indices):
        return Categorical(logits=context.logits[indices])

    policy_kl = staticmethod(kl_divergence)
