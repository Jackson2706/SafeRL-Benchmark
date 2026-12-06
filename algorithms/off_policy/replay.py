from dataclasses import dataclass
from typing import NamedTuple

import torch

from saferl.algorithms.common import TorchAlgorithm
from saferl.components.buffers import ReplayBuffer
from saferl.components.optimization import Lagrange


@dataclass
class ReplayConfig:
    hidden: tuple[int, ...] = (128, 128)
    lr: float = 3e-4
    lr_decay: float = 1.0
    lr_decay_steps: int = 1000
    gamma: float = 0.99
    cost_gamma: float = 0.99
    capacity: int = 100000
    batch_size: int = 128
    warmup: int = 1000
    tau: float = 0.005
    update_interval: int = 1
    target_interval: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_steps: int = 10000
    entropy_alpha: float = 0.2
    tune_entropy: bool = True
    cost_limit: float = 1.0
    multiplier_lr: float = 0.025
    policy_delay: int = 2
    exploration_noise: float = 0.1
    target_noise: float = 0.2
    noise_clip: float = 0.5
    device: str = "cpu"


class ReplayBatch(NamedTuple):
    observation: torch.Tensor
    action: torch.Tensor
    next_observation: torch.Tensor
    reward: torch.Tensor
    cost: torch.Tensor
    continuation: torch.Tensor


class OffPolicyAlgorithm(TorchAlgorithm):
    constrained = False
    replay_config = ReplayConfig

    def setup(self, env_spec, config):
        self.configure(env_spec, config, self.replay_config())
        cfg = self.config
        if (
            not 0 < cfg.batch_size <= cfg.capacity
            or min(cfg.update_interval, cfg.target_interval, cfg.policy_delay, cfg.epsilon_steps)
            < 1
        ):
            raise ValueError("Invalid replay batch size, capacity or update interval")
        if (
            not all(
                0 <= rate <= 1
                for rate in (cfg.gamma, cfg.cost_gamma, cfg.epsilon_start, cfg.epsilon_end)
            )
            or not 0 < cfg.tau <= 1
            or min(cfg.lr, cfg.entropy_alpha) <= 0
            or min(
                cfg.warmup,
                cfg.multiplier_lr,
                cfg.exploration_noise,
                cfg.target_noise,
                cfg.noise_clip,
            )
            < 0
        ):
            raise ValueError("Invalid off-policy hyperparameters")
        self.buffer = ReplayBuffer(cfg.capacity)
        if self.constrained:
            self.multiplier = Lagrange(cfg.cost_limit, cfg.multiplier_lr)

    def train_until(self, runtime, target_step):
        while runtime.step_count < target_step:
            observation = runtime.observation()
            action = self.training_action(observation, runtime.step_count)
            transition = runtime.collect(action)
            self.buffer.append(transition)
            if self.constrained and transition.episode_cost is not None:
                self.multiplier.update([transition.episode_cost])
            step = runtime.step_count
            if (
                step >= self.config.warmup
                and len(self.buffer) >= self.config.batch_size
                and step % self.config.update_interval == 0
            ):
                self.update(runtime, self.batch(), step)

    def training_action(self, observation, step):
        if step < self.config.warmup:
            return self.actions.space.sample()
        return self.act(observation, None, False)[0]

    def batch(self):
        transitions = self.buffer.sample(self.config.batch_size)

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=self.device)

        return ReplayBatch(
            self.observations.batch([t.observation for t in transitions]),
            self.actions.encode_batch([t.action for t in transitions], self.device),
            self.observations.batch([t.next_observation for t in transitions]),
            tensor([t.reward for t in transitions]),
            tensor([t.cost for t in transitions]),
            tensor([not t.terminated for t in transitions]),
        )

    def state_dict(self):
        return {
            **super().state_dict(),
            "replay": self.buffer.state_dict(),
            "action_rng": self.actions.space.np_random.bit_generator.state,
        }

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.buffer.load_state_dict(state["replay"])
        self.actions.space.np_random.bit_generator.state = state["action_rng"]
