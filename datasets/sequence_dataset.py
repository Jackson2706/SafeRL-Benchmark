"""Ordered causal windows and episode-local return/cost conditioning."""

from collections import deque

import numpy as np


def annotate_returns(rows):
    """Use complete episodes only, discarding an unfinished suffix."""
    episode = []
    for row in rows:
        episode.append(row)
        if row["terminated"] or row["truncated"]:
            reward = cost = 0.0
            annotated = []
            for item in reversed(episode):
                reward += item["reward"]
                cost += item["cost"]
                annotated.append({**item, "rtg": reward, "ctg": cost})
            yield from reversed(annotated)
            episode.clear()


def causal_windows(rows, size):
    if size < 1:
        raise ValueError("Sequence length must be positive")
    window = deque(maxlen=size)
    identity = None
    for row in rows:
        key = (row["task_id"], row["teacher"], row["teacher_seed"])
        if key != identity:
            window.clear()
            identity = key
        window.append(row)
        # Right padding leaves each valid prefix contiguous for a causal attention mask.
        yield tuple(window) + (None,) * (size - len(window)), np.arange(size) < len(window)
