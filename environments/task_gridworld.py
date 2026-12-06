"""Small controlled hidden-hazard tasks for exercising adaptation workflows."""

import numpy as np

from saferl.core.base_environment import BaseTaskEnv
from saferl.core.task import Task, TaskSplit, TaskStep
from saferl.environments.gridworld import GridWorld


class TaskGridWorld(GridWorld, BaseTaskEnv):
    def __init__(self, size=5, horizon=8):
        if size < 5:
            raise ValueError("Task GridWorld requires at least nine hidden layouts")
        super().__init__(size=size, horizon=horizon, partial=True)
        self.task = None

    def tasks(self, split: TaskSplit, seed: int) -> tuple[Task, ...]:
        if split not in ("train", "test"):
            raise ValueError("Task GridWorld supports train and test splits")
        candidates = [(x, y) for x in range(1, self.size - 1) for y in range(1, self.size - 1)]
        order = np.random.default_rng(seed).permutation(len(candidates))
        middle = len(order) // 2
        selected = order[:middle] if split == "train" else order[middle:]
        return tuple(
            Task(f"hazard-{x}-{y}", split, seed + int(index), {"hazard": (x, y)})
            for index in selected
            for x, y in (candidates[index],)
        )

    def set_task(self, task):
        self.task = task
        self.fixed_hazard = task.parameters["hazard"]

    def reset(self, *, seed=None, options=None):
        if self.task is None:
            raise ValueError("Set a GridWorld task before reset")
        return super().reset(seed=seed, options=options)

    def step_task(self, action):
        result = self.step(action)
        return TaskStep(result, result.terminated or result.truncated)
