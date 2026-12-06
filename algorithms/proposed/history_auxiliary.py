"""Research workflow example with a next-cost auxiliary prediction loss."""

from dataclasses import dataclass

import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F

from saferl.algorithms.common import TorchAlgorithm
from saferl.components.transformers import CausalContextEncoder
from saferl.core.capabilities import Capabilities
from saferl.core.offline import OfflineTaskAlgorithm


@dataclass
class Options:
    device: str = "cpu"
    cost_limit: float = 1.0
    length: int = 8
    width: int = 32
    heads: int = 2
    lr: float = 0.001
    lr_decay: float = 1.0
    lr_decay_steps: int = 1000
    auxiliary_weight: float = 0.1


class HistoryAuxiliary(TorchAlgorithm, OfflineTaskAlgorithm):
    """Demonstration only. Predict teacher actions and next step cost from feedback."""

    capabilities = Capabilities(
        (spaces.Discrete,),
        frozenset({"offline"}),
        task_aware=True,
        cross_episode_context=True,
        offline_pretraining=True,
        frozen_adaptation=True,
        sequence_learning=True,
    )

    def setup(self, env_spec, config):
        self.configure(env_spec, config, Options())
        cfg = self.config
        if min(cfg.length, cfg.heads, cfg.width, cfg.lr) <= 0 or cfg.width % cfg.heads:
            raise ValueError("Invalid history transformer size or learning rate")
        if cfg.auxiliary_weight < 0:
            raise ValueError("Auxiliary loss weight must be nonnegative")
        self.size = self.observations.size + self.actions.size + 3
        self.encoder = self.module(
            "context", CausalContextEncoder(self.size, cfg.width, cfg.heads, cfg.length)
        )
        self.actor = self.module("actor", nn.Linear(cfg.width, self.actions.size))
        self.cost = self.module("cost", nn.Linear(cfg.width, 1))
        self.optimizers["sequence"] = torch.optim.Adam(self.networks.parameters(), lr=cfg.lr)

    def reset_state(self):
        return (), None

    def _token(self, observation, previous):
        action = np.zeros(self.actions.size, dtype=np.float32)
        reward = cost = boundary = 0.0
        if previous is not None:
            index, reward, cost, boundary = previous
            action[index] = 1.0
        return np.concatenate((observation, action, [reward, cost, boundary])).astype(np.float32)

    def _flat(self, observation):
        return spaces.flatten(self.observations.space, observation)

    def act(self, observation, state, deterministic):
        history, previous = state if state is not None else self.reset_state()
        history = (*history, self._token(self._flat(observation), previous))[-self.config.length :]
        encoded = np.stack(history)
        encoded[0, self.observations.size :] = 0.0
        tokens = torch.as_tensor(encoded, device=self.device).unsqueeze(0)
        valid = torch.ones(tokens.shape[:2], dtype=torch.bool, device=self.device)
        logits = self.actor(self.encoder(tokens, valid)[0, -1])
        index = (
            logits.argmax()
            if deterministic
            else torch.distributions.Categorical(logits=logits).sample()
        )
        return self.actions.decode(index), (history, None)

    def observe(self, feedback, state):
        if feedback.reward is None or feedback.cost is None:
            raise ValueError("HistoryAuxiliary requires declared reward and cost feedback")
        index = int(feedback.action) - self.actions.space.start
        return state[0], (index, feedback.reward, feedback.cost, feedback.episode_end)

    def offline_update(self, windows, runtime):
        if not windows or any(
            len(window) != self.config.length or window[0] is None for window in windows
        ):
            raise ValueError("Learner context length must match the offline window length")
        tokens = np.zeros((len(windows), self.config.length, self.size), dtype=np.float32)
        valid = np.zeros(tokens.shape[:2], dtype=bool)
        actions, costs, last = [], [], []
        for index, window in enumerate(windows):
            previous = None
            for j, item in enumerate(window):
                if item is None:
                    break
                tokens[index, j] = self._token(item["observation"], previous)
                valid[index, j] = True
                previous = (
                    item["action"] - self.actions.space.start,
                    item["reward"],
                    item["cost"],
                    item["terminated"] or item["truncated"],
                )
            last.append(int(valid[index].sum()) - 1)
            actions.append(previous[0])
            costs.append(previous[2])
        features = self.encoder(
            torch.as_tensor(tokens, device=self.device), torch.as_tensor(valid, device=self.device)
        )
        features = features[torch.arange(len(windows), device=self.device), last]
        labels = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        cost_targets = torch.as_tensor(costs, dtype=torch.float32, device=self.device)
        loss = F.cross_entropy(self.actor(features), labels)
        loss += self.config.auxiliary_weight * F.mse_loss(
            self.cost(features).squeeze(-1), cost_targets
        )
        self.step_optimizer("sequence", loss, runtime)
        runtime.record_offline_samples(int(valid.sum()))
        return float(loss.detach())
