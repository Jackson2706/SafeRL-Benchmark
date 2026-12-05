"""Independent data / model / evaluation random streams derived from one root seed."""
from __future__ import annotations

import random

import numpy as np

STREAMS = ("data", "model", "eval", "baseline", "audit")


def streams(root_seed: int) -> dict:
    """Return independent numpy Generators. Changing draws in one stream never shifts another."""
    ss = np.random.SeedSequence(root_seed)
    return {name: np.random.default_rng(child) for name, child in zip(STREAMS, ss.spawn(len(STREAMS)))}


def stream_seeds(root_seed: int) -> dict:
    ss = np.random.SeedSequence(root_seed)
    return {name: int(child.generate_state(1)[0]) for name, child in zip(STREAMS, ss.spawn(len(STREAMS)))}


def seed_torch(seed: int, deterministic: bool = True):
    import torch
    random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
