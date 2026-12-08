from copy import deepcopy
from dataclasses import dataclass

import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F

from saferl.algorithms.off_policy.replay import OffPolicyAlgorithm, ReplayConfig
from saferl.components.networks import TwinQ, gaussian_sample, mlp
from saferl.components.optimization import update_target
from saferl.core.capabilities import Capabilities


@dataclass
class SACLagrangianConfig(ReplayConfig):
    scale_entropy_with_multiplier: bool = True


def _lagrangian_actor_terms(log_prob, reward, cost, alpha, penalty, scale_entropy):
    scale = 1 + penalty
    entropy = alpha * log_prob
    if scale_entropy:
        entropy = entropy / scale
    return entropy - (reward - penalty * cost) / scale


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
        reward = torch.minimum(*self.reward(batch.observation, action))
        if self.constrained:
            cost = torch.maximum(*self.cost(batch.observation, action))
            actor_loss = self.constrained_actor_loss(log_prob, reward, cost, alpha)
        else:
            actor_loss = (alpha * log_prob - reward).mean()
        self.step_optimizer("actor", actor_loss, runtime)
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
    replay_config = SACLagrangianConfig

    def constrained_actor_loss(self, log_prob, reward, cost, alpha):
        return _lagrangian_actor_terms(
            log_prob,
            reward,
            cost,
            alpha,
            self.multiplier.value,
            self.config.scale_entropy_with_multiplier,
        ).mean()


def categorical_values(logits, reward, cost, alpha):
    """Soft reward and separate expected cost over the discrete action set."""
    log_prob = logits.log_softmax(-1)
    probabilities = log_prob.exp()
    return (probabilities * (reward - alpha * log_prob)).sum(-1), (probabilities * cost).sum(-1)


class CategoricalSACLagrangian(OffPolicyAlgorithm):
    """Finite-action SAC with exact categorical expectations and an episode-cost dual."""

    capabilities = Capabilities((spaces.Discrete,), frozenset({"off_policy"}))
    constrained = True
    replay_config = SACLagrangianConfig

    def setup(self, env_spec, config):
        super().setup(env_spec, config)
        cfg = self.config
        dims = self.observations.size, self.actions.size, cfg.hidden
        self.actor = self.module("actor", mlp(*dims))
        self.optimizers["actor"] = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        for name in ("reward", "cost"):
            critic = self.module(name, nn.ModuleList([mlp(*dims), mlp(*dims)]))
            target = self.module(f"{name}_target", deepcopy(critic).requires_grad_(False))
            self.optimizers[name] = torch.optim.Adam(critic.parameters(), lr=cfg.lr)
            setattr(self, name, critic)
            setattr(self, f"{name}_target", target)
        self.temperature = self.module(
            "temperature", Temperature(cfg.entropy_alpha, cfg.tune_entropy)
        )
        if cfg.tune_entropy:
            self.optimizers["temperature"] = torch.optim.Adam(
                self.temperature.parameters(), lr=cfg.lr
            )

    @torch.no_grad()
    def act(self, observation, state, deterministic):
        logits = self.actor(self.observations.batch([observation]))[0]
        if deterministic:
            return int(logits.argmax()), None
        return int(torch.distributions.Categorical(logits=logits).sample()), None

    def actor_loss(self, logits, reward, cost, alpha):
        log_prob = logits.log_softmax(-1)
        terms = _lagrangian_actor_terms(
            log_prob,
            reward,
            cost,
            alpha,
            self.multiplier.value,
            self.config.scale_entropy_with_multiplier,
        )
        return (log_prob.exp() * terms).sum(-1).mean()

    def update(self, runtime, batch, step):
        cfg = self.config
        alpha = self.temperature.log_alpha.detach().exp()
        with torch.no_grad():
            reward = torch.minimum(*(net(batch.next_observation) for net in self.reward_target))
            cost = torch.maximum(*(net(batch.next_observation) for net in self.cost_target))
            next_reward, next_cost = categorical_values(
                self.actor(batch.next_observation), reward, cost, alpha
            )
            targets = (
                batch.reward + cfg.gamma * batch.continuation * next_reward,
                batch.cost + cfg.cost_gamma * batch.continuation * next_cost,
            )
        for name, target in zip(("reward", "cost"), targets, strict=True):
            critic = getattr(self, name)
            loss = sum(
                F.mse_loss(
                    net(batch.observation)
                    .gather(-1, batch.action.long().reshape(-1, 1))
                    .squeeze(-1),
                    target,
                )
                for net in critic
            )
            self.step_optimizer(name, loss, runtime)
        logits = self.actor(batch.observation)
        with torch.no_grad():
            reward = torch.minimum(*(net(batch.observation) for net in self.reward))
            cost = torch.maximum(*(net(batch.observation) for net in self.cost))
        self.step_optimizer("actor", self.actor_loss(logits, reward, cost, alpha), runtime)
        if cfg.tune_entropy:
            entropy = torch.distributions.Categorical(logits=logits.detach()).entropy()
            target_entropy = 0.98 * torch.tensor(float(self.actions.size)).log().item()
            self.step_optimizer(
                "temperature",
                (self.temperature.log_alpha * (entropy - target_entropy)).mean(),
                runtime,
            )
        update_target(self.reward_target, self.reward, cfg.tau)
        update_target(self.cost_target, self.cost, cfg.tau)
