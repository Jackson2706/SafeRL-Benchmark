import random
from copy import deepcopy

import torch
from gymnasium import spaces
from torch.nn import functional as F

from saferl.algorithms.off_policy.replay import OffPolicyAlgorithm
from saferl.components.networks import mlp
from saferl.components.optimization import update_target
from saferl.core.capabilities import Capabilities


class DQN(OffPolicyAlgorithm):
    capabilities = Capabilities((spaces.Discrete,), frozenset({"off_policy"}))

    def setup(self, env_spec, config):
        super().setup(env_spec, config)
        self.q = self.module(
            "q", mlp(self.observations.size, self.actions.size, self.config.hidden)
        )
        self.target = self.module("target", deepcopy(self.q).requires_grad_(False))
        self.optimizers["q"] = torch.optim.Adam(self.q.parameters(), lr=self.config.lr)

    @torch.no_grad()
    def act(self, observation, state, deterministic):
        if not deterministic and random.random() < self.config.epsilon_end:
            return random.randrange(self.actions.size) + int(self.actions.space.start), None
        action = self.q(self.observations.batch([observation])).argmax(-1)
        return self.actions.decode(action), None

    def training_action(self, observation, step):
        cfg = self.config
        fraction = min(step / cfg.epsilon_steps, 1)
        epsilon = cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)
        if step < cfg.warmup or random.random() < epsilon:
            return self.actions.space.sample()
        return self.act(observation, None, True)[0]

    def update(self, runtime, batch, step):
        with torch.no_grad():
            target = (
                batch.reward
                + self.config.gamma
                * batch.continuation
                * self.target(batch.next_observation).max(-1).values
            )
        chosen = self.q(batch.observation).gather(1, batch.action[:, None]).squeeze(1)
        self.step_optimizer("q", F.smooth_l1_loss(chosen, target), runtime)
        if step % self.config.target_interval < self.config.update_interval:
            update_target(self.target, self.q, 1.0)
