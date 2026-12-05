from copy import deepcopy

import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F

from saferl.algorithms.off_policy.replay import OffPolicyAlgorithm
from saferl.components.networks import TwinQ, gaussian_sample, mlp
from saferl.components.optimization import update_target
from saferl.core.capabilities import Capabilities


class Temperature(nn.Module):
    def __init__(self, initial, trainable):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.tensor(initial).log(), requires_grad=trainable)


class SAC(OffPolicyAlgorithm):
    capabilities = Capabilities((spaces.Box,), frozenset({"off_policy"}))

    def setup(self, env_spec, config):
        super().setup(env_spec, config)
        cfg = self.config
        self.actor = self.module(
            "actor", mlp(self.observations.size, self.actions.size * 2, cfg.hidden)
        )
        self.optimizers["actor"] = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.reward, self.reward_target = self.build_critics("reward")
        if self.constrained:
            self.cost, self.cost_target = self.build_critics("cost")
        self.temperature = self.module(
            "temperature", Temperature(cfg.entropy_alpha, cfg.tune_entropy)
        )
        if cfg.tune_entropy:
            self.optimizers["temperature"] = torch.optim.Adam(
                self.temperature.parameters(), lr=cfg.lr
            )

    def build_critics(self, name):
        critic = self.module(
            name, TwinQ(self.observations.size, self.actions.size, self.config.hidden)
        )
        target = self.module(f"{name}_target", deepcopy(critic).requires_grad_(False))
        self.optimizers[name] = torch.optim.Adam(critic.parameters(), lr=self.config.lr)
        return critic, target

    def sample(self, observations, deterministic=False):
        mean, log_std = self.actor(observations).chunk(2, dim=-1)
        action, log_prob, _ = gaussian_sample(mean, log_std.clamp(-20, 2), deterministic)
        return action, log_prob

    @torch.no_grad()
    def act(self, observation, state, deterministic):
        action, _ = self.sample(self.observations.batch([observation]), deterministic)
        return self.actions.decode(action[0]), None

    def update_critic(self, name, critic, batch, target, runtime):
        values = critic(batch.observation, batch.action)
        loss = sum(F.mse_loss(value, target) for value in values)
        self.step_optimizer(name, loss, runtime)

    def update(self, runtime, batch, step):
        cfg = self.config
        alpha = self.temperature.log_alpha.detach().exp()
        with torch.no_grad():
            action, log_prob = self.sample(batch.next_observation)
            next_reward = torch.minimum(*self.reward_target(batch.next_observation, action))
            reward_target = batch.reward + cfg.gamma * batch.continuation * (
                next_reward - alpha * log_prob
            )
            if self.constrained:
                next_cost = torch.maximum(*self.cost_target(batch.next_observation, action))
                cost_target = batch.cost + cfg.cost_gamma * batch.continuation * next_cost
        self.update_critic("reward", self.reward, batch, reward_target, runtime)
        critics = [self.reward]
        if self.constrained:
            self.update_critic("cost", self.cost, batch, cost_target, runtime)
            critics.append(self.cost)
        for critic in critics:
            critic.requires_grad_(False)
        action, log_prob = self.sample(batch.observation)
        objective = torch.minimum(*self.reward(batch.observation, action))
        if self.constrained:
            penalty = self.multiplier.value
            objective = (
                objective - penalty * torch.maximum(*self.cost(batch.observation, action))
            ) / (1 + penalty)
        self.step_optimizer("actor", (alpha * log_prob - objective).mean(), runtime)
        for critic in critics:
            critic.requires_grad_(True)
        if cfg.tune_entropy:
            alpha_loss = -(
                self.temperature.log_alpha * (log_prob.detach() - self.actions.size)
            ).mean()
            self.step_optimizer("temperature", alpha_loss, runtime)
        update_target(self.reward_target, self.reward, cfg.tau)
        if self.constrained:
            update_target(self.cost_target, self.cost, cfg.tau)


class SACLagrangian(SAC):
    constrained = True
