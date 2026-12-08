import random
from dataclasses import dataclass

import torch

from saferl.core.types import Transition


@dataclass
class RolloutItem:
    transition: Transition
    state: torch.Tensor | None
    latent: torch.Tensor
    log_prob: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.entries: list[Transition] = []
        self.cursor = 0

    def __len__(self):
        return len(self.entries)

    def append(self, transition: Transition):
        if len(self.entries) < self.capacity:
            self.entries.append(transition)
        else:
            self.entries[self.cursor] = transition
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, size: int) -> list[Transition]:
        return random.sample(self.entries, size)

    def state_dict(self):
        return {"entries": self.entries, "cursor": self.cursor}

    def load_state_dict(self, state):
        self.entries = state["entries"]
        self.cursor = state["cursor"]


class SequenceReplayBuffer(ReplayBuffer):
    """Sample contiguous single-lane sequences without crossing episode boundaries."""

    def sample_sequences(self, size: int, length: int) -> list[list[Transition]]:
        if size < 1 or length < 1:
            raise ValueError("Sequence batch size and length must be positive")
        ordered = self.entries
        if len(ordered) == self.capacity:
            ordered = ordered[self.cursor :] + ordered[: self.cursor]
        starts = [
            start
            for start in range(len(ordered) - length + 1)
            if not any(t.terminated or t.truncated for t in ordered[start : start + length - 1])
        ]
        if len(starts) < size:
            raise ValueError(f"requested {size} sequences, but only {len(starts)} valid starts")
        return [ordered[start : start + length] for start in random.sample(starts, size)]
