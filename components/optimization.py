from dataclasses import dataclass

import numpy as np
import torch


def gae(signal, value, next_value, terminated, truncated, gamma, trace):
    """Bootstrap across truncation, but end the eligibility trace at any boundary."""
    delta = signal + gamma * (~terminated) * next_value - value
    advantages = torch.empty_like(delta)
    carry = 0.0
    for index in reversed(range(len(delta))):
        carry = delta[index] + gamma * trace * (~(terminated[index] | truncated[index])) * carry
        advantages[index] = carry
    return advantages, advantages + value


def normalize_advantage(advantage):
    return (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)


@torch.no_grad()
def update_target(target, source, fraction):
    for destination, current in zip(target.parameters(), source.parameters(), strict=True):
        destination.lerp_(current, fraction)


@dataclass
class Lagrange:
    limit: float
    lr: float = 0.01
    value: float = 0.0

    def update(self, episode_costs):
        if episode_costs:
            error = float(np.mean(episode_costs)) - self.limit
            self.value = max(0.0, self.value + self.lr * error)


@dataclass
class PIDLagrange:
    limit: float
    kp: float = 0.1
    ki: float = 0.01
    kd: float = 0.01
    value: float = 0.0
    integral: float = 0.0
    previous_cost: float | None = None

    def update(self, episode_costs):
        if episode_costs:
            cost = float(np.mean(episode_costs))
            error = cost - self.limit
            derivative = 0.0 if self.previous_cost is None else max(0.0, cost - self.previous_cost)
            self.integral = max(0.0, self.integral + self.ki * error)
            self.value = max(0.0, self.kp * error + self.integral + self.kd * derivative)
            self.previous_cost = cost


class RunningNormalizer(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("sum_squares", torch.zeros(shape))
        self.register_buffer("count", torch.tensor(0, dtype=torch.int64))

    @torch.no_grad()
    def update(self, batch):
        if not len(batch):
            return
        difference = batch.mean(0) - self.mean
        new_count = self.count + len(batch)
        self.sum_squares.add_(
            (batch - batch.mean(0)).square().sum(0)
            + difference.square() * self.count * len(batch) / new_count
        )
        self.mean.add_(difference * len(batch) / new_count)
        self.count.copy_(new_count)

    def forward(self, batch):
        if self.count == 0:
            return batch
        return (batch - self.mean) / (self.sum_squares / self.count + 1e-8).sqrt()
