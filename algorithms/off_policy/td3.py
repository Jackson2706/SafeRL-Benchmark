from copy import deepcopy

import torch

from saferl.algorithms.off_policy.replay import OffPolicyAlgorithm
from saferl.algorithms.off_policy.sac import SAC
from saferl.components.networks import mlp
from saferl.components.optimization import update_target


class TD3Lagrangian(OffPolicyAlgorithm):
    capabilities = SAC.capabilities
    constrained = True
    build_critics = SAC.build_critics
    update_critic = SAC.update_critic

    def setup(self, env_spec, config):
        super().setup(env_spec, config)
        cfg = self.config
        self.actor = self.module(
            "actor", mlp(self.observations.size, self.actions.size, cfg.hidden)
        )
        self.actor_target = self.module("actor_target", deepcopy(self.actor).requires_grad_(False))
        self.reward, self.reward_target = self.build_critics("reward")
        self.cost, self.cost_target = self.build_critics("cost")
        self.optimizers["actor"] = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_iterations = 0

    @torch.no_grad()
    def act(self, observation, state, deterministic):
        action = self.actor(self.observations.batch([observation]))[0].tanh()
        if not deterministic:
            action = action + torch.randn_like(action) * self.config.exploration_noise
        return self.actions.decode(action.clamp(-1, 1)), None

    def update(self, runtime, batch, step):
        cfg = self.config
        with torch.no_grad():
            action = self.actor_target(batch.next_observation).tanh()
            noise = (torch.randn_like(action) * cfg.target_noise).clamp(
                -cfg.noise_clip, cfg.noise_clip
            )
            action = (action + noise).clamp(-1, 1)
            reward = torch.minimum(*self.reward_target(batch.next_observation, action))
            cost = torch.maximum(*self.cost_target(batch.next_observation, action))
            reward_target = batch.reward + cfg.gamma * batch.continuation * reward
            cost_target = batch.cost + cfg.cost_gamma * batch.continuation * cost
        self.update_critic("reward", self.reward, batch, reward_target, runtime)
        self.update_critic("cost", self.cost, batch, cost_target, runtime)
        self.critic_iterations += 1
        if self.critic_iterations % cfg.policy_delay == 0:
            self.reward.requires_grad_(False)
            self.cost.requires_grad_(False)
            action = self.actor(batch.observation).tanh()
            reward = self.reward.first(torch.cat((batch.observation, action), -1)).squeeze(-1)
            cost = torch.maximum(*self.cost(batch.observation, action))
            penalty = self.multiplier.value
            self.step_optimizer(
                "actor", ((penalty * cost - reward) / (1 + penalty)).mean(), runtime
            )
            self.reward.requires_grad_(True)
            self.cost.requires_grad_(True)
            for target, source in (
                (self.actor_target, self.actor),
                (self.reward_target, self.reward),
                (self.cost_target, self.cost),
            ):
                update_target(target, source, cfg.tau)

    def state_dict(self):
        return {**super().state_dict(), "critic_iterations": self.critic_iterations}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.critic_iterations = state["critic_iterations"]
