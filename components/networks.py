import math

import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F


def mlp(inputs, outputs, hidden=(64, 64)):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.Tanh()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class CNNEncoder(nn.Sequential):
    """Encoder for channel-first floating image tensors."""

    def __init__(self, channels, features):
        super().__init__(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, features),
        )


class MultimodalEncoder(nn.Module):
    def __init__(self, encoders):
        super().__init__()
        self.encoders = nn.ModuleDict(encoders)

    def forward(self, observations):
        return torch.cat(
            [encoder(observations[name]) for name, encoder in self.encoders.items()], dim=-1
        )


class ObservationEncoder:
    """Deterministic Gymnasium flattening, including one-hot discrete observations."""

    def __init__(self, space, device):
        self.space, self.device = space, device
        self.size = spaces.flatdim(space)

    def batch(self, observations):
        vectors = np.stack([spaces.flatten(self.space, value) for value in observations])
        return torch.as_tensor(vectors, dtype=torch.float32, device=self.device)


class ActionCodec(nn.Module):
    def __init__(self, space):
        super().__init__()
        self.space = space
        self.discrete = isinstance(space, spaces.Discrete)
        if self.discrete:
            self.size = int(space.n)
        else:
            low = torch.as_tensor(space.low.ravel(), dtype=torch.float32)
            high = torch.as_tensor(space.high.ravel(), dtype=torch.float32)
            self.size = low.numel()
            self.register_buffer("center", (high + low) / 2)
            self.register_buffer("scale", (high - low) / 2)

    def decode(self, action):
        if self.discrete:
            return int(action.item()) + int(self.space.start)
        value = (action * self.scale + self.center).detach().cpu().numpy()
        return np.clip(value.reshape(self.space.shape), self.space.low, self.space.high).astype(
            self.space.dtype
        )

    def encode_batch(self, actions, device):
        if self.discrete:
            return torch.as_tensor(actions, device=device, dtype=torch.long) - self.space.start
        values = torch.as_tensor(np.stack(actions), device=device, dtype=torch.float32)
        return (values.reshape(len(actions), self.size) - self.center) / self.scale


def gaussian_sample(mean, log_std, deterministic=False):
    distribution = torch.distributions.Normal(mean, log_std.exp())
    latent = mean if deterministic else distribution.rsample()
    return latent.tanh(), squashed_log_prob(distribution, latent), latent


def squashed_log_prob(distribution, latent):
    log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
    return (distribution.log_prob(latent) - log_jacobian).sum(-1)


class TwinQ(nn.Module):
    def __init__(self, observation_size, action_size, hidden):
        super().__init__()
        self.first = mlp(observation_size + action_size, 1, hidden)
        self.second = mlp(observation_size + action_size, 1, hidden)

    def forward(self, observation, action):
        joined = torch.cat((observation, action), dim=-1)
        return self.first(joined).squeeze(-1), self.second(joined).squeeze(-1)
