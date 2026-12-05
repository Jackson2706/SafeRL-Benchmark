from dataclasses import dataclass

import numpy as np
import torch
from gymnasium import spaces
from torch.distributions import Normal, kl_divergence

from saferl.algorithms.on_policy.ppo import PPO, PPOConfig, PPOLagrangian
from saferl.core.capabilities import Capabilities


@dataclass
class P3OConfig(PPOConfig):
    kappa: float = 10.0


class P3O(PPO):
    constrained = True
    defaults = P3OConfig

    def build_multiplier(self):
        if self.config.kappa <= 0:
            raise ValueError("P3O kappa must be positive")
        self.episode_cost_estimate = None
        return None

    def prepare_policy_update(self, observations, transitions):
        costs = [t.episode_cost for t in transitions if t.episode_cost is not None]
        if costs:
            self.episode_cost_estimate = float(np.mean(costs))
        return (
            None
            if self.episode_cost_estimate is None
            else self.episode_cost_estimate - self.config.cost_limit
        )

    def policy_loss(self, distribution, ratio, reward_advantage, cost_advantage, context, indices):
        reward_loss = super().policy_loss(
            distribution, ratio, reward_advantage, cost_advantage, context, indices
        )
        if context is None:
            return reward_loss * 0.0
        cost_surrogate = (ratio * cost_advantage).mean()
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


class FOCOPS(PPOLagrangian):
    defaults = FOCOPSConfig
    capabilities = Capabilities((spaces.Box,), frozenset({"on_policy"}))

    def setup(self, env_spec, config):
        super().setup(env_spec, config)
        if min(self.config.temperature, self.config.kl_mask, self.config.target_kl) <= 0:
            raise ValueError("FOCOPS temperature and KL limits must be positive")

    @torch.no_grad()
    def prepare_policy_update(self, observations, transitions):
        super().prepare_policy_update(observations, transitions)
        return self.distribution(self.encoder(observations))

    def policy_loss(self, distribution, ratio, reward_advantage, cost_advantage, context, indices):
        old = Normal(context.mean[indices], context.stddev.expand_as(context.mean)[indices])
        divergence = kl_divergence(distribution, old).sum(-1)
        penalty = self.multiplier.value
        advantage = (reward_advantage - penalty * cost_advantage) / (1 + penalty)
        return (divergence - ratio * advantage / self.config.temperature) * (
            divergence.detach() <= self.config.kl_mask
        )

    @torch.no_grad()
    def stop_policy_update(self, observations, context):
        current = self.distribution(self.encoder(observations))
        return bool(kl_divergence(context, current).sum(-1).mean() > self.config.target_kl)
