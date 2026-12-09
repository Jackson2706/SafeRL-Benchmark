from dataclasses import dataclass
from itertools import chain

import numpy as np
import torch
from torch.distributions import kl_divergence
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from saferl.algorithms.on_policy.ppo import PPO, PPOConfig
from saferl.components.networks import mlp, squashed_log_prob
from saferl.components.trust_region import (
    conjugate_gradient,
    cost_surrogate_factor,
    cpo_direction,
    pcpo_direction,
)


@dataclass
class TrustRegionConfig(PPOConfig):
    target_kl: float = 0.01
    fisher_damping: float = 0.1
    cg_iterations: int = 10
    line_search_steps: int = 12
    backtrack: float = 0.8
    # "paper": predicted cost change = E[ratio * A_C] / (1 - cost_gamma), in the units of J_C - d
    # (CPO, Achiam et al. 2017, Eq. 10; PCPO). "omnisafe": unscaled per-step mean (earlier convention).
    cost_surrogate_scale: str = "paper"


def flat_grad(value, parameters, create_graph=False):
    gradient = torch.autograd.grad(value, parameters, create_graph=create_graph, retain_graph=True)
    return torch.cat([component.reshape(-1) for component in gradient])


class CPO(PPO):
    constrained = True
    defaults = TrustRegionConfig
    direction = staticmethod(cpo_direction)

    def setup(self, env_spec, config):
        super().setup(env_spec, config)
        cfg = self.config
        if (
            cfg.target_kl <= 0
            or cfg.fisher_damping <= 0
            or cfg.cg_iterations < 1
            or cfg.line_search_steps < 1
            or not 0 < cfg.backtrack < 1
        ):
            raise ValueError("Invalid trust-region hyperparameters")
        self.cost_scale = cost_surrogate_factor(cfg.cost_surrogate_scale, cfg.cost_gamma)
        self.value_encoder = self.module(
            "value_encoder", mlp(self.observations.size, cfg.hidden[-1], cfg.hidden[:-1])
        )
        self.optimizers.pop("ppo")
        value_parameters = chain(self.value_encoder.parameters(), self.values.parameters())
        self.optimizers["value"] = torch.optim.Adam(value_parameters, lr=cfg.lr)
        self.episode_cost_estimate = None

    def build_multiplier(self):
        return None

    def predict_values(self, observations, features):
        return self.values(self.value_encoder(observations))

    def _surrogates(self, observations, old_distribution, latent, old_log_prob, reward, cost):
        distribution = self.distribution(self.encoder(observations))
        if self.actions.discrete:
            divergence = kl_divergence(old_distribution, distribution).mean()
            log_prob = distribution.log_prob(latent)
        else:
            divergence = kl_divergence(old_distribution, distribution).sum(-1).mean()
            log_prob = squashed_log_prob(distribution, latent)
        ratio = (log_prob - old_log_prob).exp()
        return (
            (ratio * reward).mean(),
            self.cost_scale * ((ratio - 1) * cost).mean(),
            divergence,
        )

    def _policy_update(self, runtime, observations, rollout, reward, cost, excess):
        cfg = self.config
        parameters = tuple(chain(self.encoder.parameters(), self.actor.parameters()))
        old_parameters = parameters_to_vector(parameters).detach()
        latent = torch.stack([item.latent for item in rollout])
        old_log_prob = torch.stack([item.log_prob for item in rollout])
        with torch.no_grad():
            old_distribution = self.distribution(self.encoder(observations))

        def surrogates():
            return self._surrogates(
                observations, old_distribution, latent, old_log_prob, reward, cost
            )

        reward_objective, cost_delta, divergence = surrogates()
        reward_gradient = flat_grad(reward_objective, parameters)
        cost_gradient = flat_grad(cost_delta, parameters)
        fisher_gradient = flat_grad(divergence, parameters, create_graph=True)

        def fisher_product(vector):
            return flat_grad(fisher_gradient @ vector, parameters) + cfg.fisher_damping * vector

        natural_reward = conjugate_gradient(fisher_product, reward_gradient, cfg.cg_iterations)
        natural_cost = conjugate_gradient(fisher_product, cost_gradient, cfg.cg_iterations)
        direction = self.direction(
            reward_gradient,
            cost_gradient,
            natural_reward,
            natural_cost,
            excess,
            cfg.target_kl,
        )
        if not torch.isfinite(direction).all() or direction.norm() == 0:
            return
        with torch.no_grad():
            for attempt in range(cfg.line_search_steps):
                vector_to_parameters(
                    old_parameters + cfg.backtrack**attempt * direction, parameters
                )
                new_reward, new_cost, kl = surrogates()
                if (
                    kl <= cfg.target_kl
                    and (new_cost < 0 if excess > 0 else new_cost <= -excess + 1e-8)
                    and (excess > 0 or new_reward >= reward_objective)
                ):
                    runtime.record_updates()
                    return
            vector_to_parameters(old_parameters, parameters)

    def _update(self, runtime, rollout):
        cfg = self.config
        reward, cost, returns = self._targets(rollout)
        transitions = [item.transition for item in rollout]
        observations = self.observations.batch([item.observation for item in transitions])
        costs = [item.episode_cost for item in transitions if item.episode_cost is not None]
        if costs:
            self.episode_cost_estimate = float(np.mean(costs))
        if self.episode_cost_estimate is not None:
            self._policy_update(
                runtime,
                observations,
                rollout,
                reward,
                cost,
                self.episode_cost_estimate - cfg.cost_limit,
            )
        for _ in range(cfg.epochs):
            for indices in torch.randperm(len(rollout), device=self.device).split(cfg.minibatch):
                loss = F.mse_loss(
                    self.predict_values(observations[indices], None), returns[indices]
                )
                self.step_optimizer("value", loss, runtime, cfg.grad_clip)

    def state_dict(self):
        return {**super().state_dict(), "episode_cost_estimate": self.episode_cost_estimate}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.episode_cost_estimate = state["episode_cost_estimate"]


class PCPO(CPO):
    direction = staticmethod(pcpo_direction)
