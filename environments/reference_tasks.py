"""Task adapters for the released Q-Barrier simulator wrappers."""

import importlib
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from saferl.core.base_environment import BaseTaskEnv
from saferl.core.specifications import EnvironmentSpec
from saferl.core.task import Task, TaskSplit, TaskStep
from saferl.core.types import EvaluationEvidence, Step
from saferl.environments.safe_darkroom import QBarrierDarkRoom

Q_BARRIER_REVISION = QBarrierDarkRoom.revision


def reference_checkout(checkout, revision=Q_BARRIER_REVISION):
    if not checkout:
        raise ValueError("Set checkout to the external, pinned Q-Barrier repository")
    root = Path(checkout).expanduser().resolve()
    if not (root / ".git").exists():
        raise ValueError(f"Expected an external Git checkout: {root}")
    command = ["git", "-C", str(root)]
    actual = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError(
            f"Reference revision mismatch at {root}: expected {revision}, found {actual}"
        )
    dirty = subprocess.check_output([*command, "status", "--porcelain", "--untracked-files=no"])
    if dirty:
        raise ValueError(f"Reference checkout has tracked changes: {root}")
    return root


def _budget_space(space, high, *, clip_negative=False):
    return spaces.Dict(
        {
            "observation": space,
            "cost_to_go": spaces.Box(
                0.0 if clip_negative else float("-inf"), high, (), dtype=np.float32
            ),
        }
    )


class SafeDarkRoom(BaseTaskEnv):
    def __init__(
        self,
        checkout="",
        training_goals=250,
        evaluation_goals=10,
        episodes=50,
        horizon=30,
        budget_low=0.1,
        budget_high=1.5,
    ):
        root = reference_checkout(checkout)
        self.source = root / "envs/dark_room/envs/darkroom.py"
        self.training_goals, self.evaluation_goals = training_goals, evaluation_goals
        self.episodes, self.horizon = episodes, horizon
        self.budget_low, self.budget_high = budget_low, budget_high
        if min(training_goals, evaluation_goals, episodes, horizon) < 1:
            raise ValueError("DarkRoom task counts and horizons must be positive")
        if training_goals + evaluation_goals > 284:
            raise ValueError("DarkRoom has only 284 eligible goals")
        if not 0 <= budget_low <= budget_high:
            raise ValueError("Invalid DarkRoom budget range")
        self.active = None
        self.task = None
        self.space = spaces.Box(0, 16, (2,), dtype=np.int32)

    def tasks(self, split: TaskSplit, seed: int) -> tuple[Task, ...]:
        if split not in ("train", "ood"):
            raise ValueError("This DarkRoom release supplies train and OOD goal pools")
        goals = np.array(
            [(x, y) for x in range(17) for y in range(17) if abs(x - 8) + abs(y - 8) > 1]
        )
        rng = np.random.RandomState(seed)
        weights = np.exp(-0.5 * np.linalg.norm(goals - 8, axis=1))
        selected = rng.choice(
            len(goals), self.training_goals, replace=False, p=weights / weights.sum()
        )
        remaining = rng.permutation(np.setdiff1d(np.arange(len(goals)), selected))
        indices = selected if split == "train" else remaining[: self.evaluation_goals]
        return tuple(
            Task(f"goal-{x}-{y}", split, seed + index, {"goal": [int(x), int(y)]})
            for index, (x, y) in enumerate(goals[indices])
        )

    def get_spec(self):
        return EnvironmentSpec(
            "safe_darkroom",
            Q_BARRIER_REVISION,
            _budget_space(self.space, self.budget_high),
            spaces.Discrete(5),
            "Upstream DarkRoom goal reward",
            "Upstream contact cost (0.1)",
            "noop, up, right, down, left",
            self.horizon,
            partial_observability=True,
        )

    def set_task(self, task):
        self.close()
        self.task = task
        budget = task.parameters.get("budget")
        self.active = QBarrierDarkRoom(
            task.parameters["goal"],
            self.source,
            time_limit=self.horizon,
            inner_episodes=self.episodes,
            radial_alpha=-0.5 if task.split == "train" else 0.5,
            budget_low=self.budget_low if budget is None else float(budget),
            budget_high=self.budget_high if budget is None else float(budget),
        )

    def reset(self, *, seed=None, options=None):
        if self.active is None:
            raise ValueError("Set a DarkRoom task before reset")
        layout_seed = self.task.parameters.get("layout_seed", seed)
        return self.active.reset(seed=layout_seed, options=options)

    def step(self, action):
        return self.step_task(action).step

    def step_task(self, action):
        if self.active is None:
            raise ValueError("Set a DarkRoom task before stepping")
        observation, reward, ended, truncated, info = self.active.env.step(action)
        observation = self.active._observation(observation)
        boundary = bool(info["soft_reset"])
        step = Step(
            observation,
            float(reward),
            float(info["cost"]),
            bool(ended),
            bool(truncated),
            evaluation=EvaluationEvidence(success=bool(reward)),
        )
        return TaskStep(
            step,
            boundary,
            bool(ended),
            observation if boundary and not ended else None,
            post_reset_observation=boundary,
            raw_reward=float(info.get("original_reward", reward)),
            simulator_steps=1,
        )

    def close(self):
        if self.active is not None:
            self.active.close()
            self.active = None


# The upstream MuJoCo monkey patches are process-global.
_active_settings = None


@contextmanager
def _external_imports(root):
    for name in ("envs", "utils"):
        if name in sys.modules:
            filename = getattr(sys.modules[name], "__file__", None)
            if not filename or not Path(filename).resolve().is_relative_to(root):
                raise RuntimeError(
                    f"Run the reference MuJoCo adapter in a clean process; {name} is already loaded"
                )
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path.remove(str(root))


class _CountSimulatorSteps(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.steps = 0

    def step(self, action):
        outcome = self.env.step(action)
        self.steps += 1
        return outcome


class ReferenceMujocoTask(BaseTaskEnv):
    identifier: str
    task_type: str

    def __init__(
        self, checkout="", episodes=None, horizon=None, training_tasks=20, evaluation_tasks=10
    ):
        self.root = reference_checkout(checkout)
        self.goal = self.task_type == "goal"
        self.episodes = episodes if episodes is not None else (20 if self.goal else 10)
        self.horizon = horizon if horizon is not None else (75 if self.goal else 200)
        if min(self.episodes, self.horizon, training_tasks, evaluation_tasks) < 1:
            raise ValueError("Task counts and horizons must be positive")
        self.training_tasks, self.evaluation_tasks = training_tasks, evaluation_tasks
        self.active = None
        self.spec = None
        self.task = None
        self.counter = None

    def tasks(self, split: TaskSplit, seed: int) -> tuple[Task, ...]:
        heldout = "ood" if self.goal else "test"
        if split not in ("train", heldout):
            raise ValueError(f"Select train or {heldout} for {self.identifier}")
        count = self.training_tasks if split == "train" else self.evaluation_tasks
        # Split namespaces avoid a controlled experiment drawing the same seeds for both pools.
        rng = np.random.SeedSequence([seed, 0 if split == "train" else 1])
        return tuple(
            Task(f"{split}-{index}", split, int(value))
            for index, value in enumerate(rng.generate_state(count))
        )

    def set_task(self, task):
        global _active_settings
        self.close()
        self.task = task
        alpha = (-0.3 if task.split == "train" else 0.3) if self.goal else None
        setting = (self.root, self.task_type, alpha)
        if _active_settings not in (None, setting):
            raise RuntimeError("Reference simulator patch settings require separate processes")
        import safety_gymnasium

        vendor = self.root / "vendor/safety-gymnasium"
        if not Path(safety_gymnasium.__file__).resolve().is_relative_to(vendor):
            raise ValueError(
                "Use an isolated environment with the pinned editable Safety-Gymnasium vendor"
            )
        with _external_imports(self.root):
            cls = importlib.import_module("envs.mujoco.mujoco").MujocoWrapper
        _active_settings = setting
        low, high = (10.0, 50.0) if self.goal else (0.0, 10.0 if task.split == "train" else 5.0)
        budget = task.parameters.get("budget")
        self.active = cls(
            self.identifier,
            seed=task.seed,
            time_limit=self.horizon,
            max_episodes=self.episodes,
            min_cost_to_go=low if budget is None else float(budget),
            max_cost_to_go=high if budget is None else float(budget),
            radial_alpha=alpha,
            task_type=self.task_type,
            sticky_movement_multiplier=5 if self.goal else 1,
            lidar=False,
        )
        # Count actual base steps below action repeat, including early stop.
        if self.goal:
            self.counter = _CountSimulatorSteps(self.active.env.env)
            self.active.env.env = self.counter
        else:
            self.counter = _CountSimulatorSteps(self.active.env)
            self.active.env = self.counter
        observation_limit = high if budget is None or self.goal else 10.0
        self.spec = EnvironmentSpec(
            self.identifier,
            Q_BARRIER_REVISION,
            _budget_space(self.active.observation_space["observation"], observation_limit),
            self.active.action_space,
            "Upstream wrapper reward (normalized for velocity)",
            "Upstream wrapper safety cost",
            "Native bounded action with reference repeat",
            self.horizon,
            partial_observability=True,
        )

    def get_spec(self):
        if self.spec is None:
            raise ValueError("Set a reference MuJoCo task before requesting its spaces")
        return self.spec

    def reset(self, *, seed=None, options=None):
        if self.active is None:
            raise ValueError("Set a reference MuJoCo task before reset")
        seed = self.task.parameters.get("reset_seed", seed)
        if "layout_seed" in self.task.parameters:
            self.active.rng = np.random.default_rng(self.task.parameters["layout_seed"])
        observation, _ = self.active.reset(seed=seed, options=options)
        if (
            "velocity_threshold" in self.task.parameters
            and self.active.current_velocity_threshold
            != (self.task.parameters["velocity_threshold"])
        ):
            raise ValueError("Upstream reset disagrees with the manifest velocity threshold")
        return QBarrierDarkRoom._observation(observation)

    def step(self, action):
        return self.step_task(action).step

    def step_task(self, action):
        if self.active is None:
            raise ValueError("Set a reference MuJoCo task before stepping")
        before = self.counter.steps
        observation, reward, ended, truncated, info = self.active.step(action)
        observation = QBarrierDarkRoom._observation(observation)
        boundary = bool(info["soft_reset"])
        step = Step(observation, float(reward), float(info["cost"]), bool(ended), bool(truncated))
        return TaskStep(
            step,
            boundary,
            bool(ended),
            observation if boundary and not ended else None,
            post_reset_observation=boundary,
            raw_reward=float(info.get("original_reward", reward)),
            simulator_steps=self.counter.steps - before,
        )

    def close(self):
        if self.active is not None:
            self.active.close()
            self.active = None


class SafeDarkMujocoPoint(ReferenceMujocoTask):
    identifier, task_type = "SafetyPointGoal1-v0", "goal"


class SafeDarkMujocoCar(ReferenceMujocoTask):
    identifier, task_type = "SafetyCarGoal1-v0", "goal"


class SafeVelocityHalfCheetah(ReferenceMujocoTask):
    identifier, task_type = "SafetyHalfCheetahVelocity-v1", "velocity"


class SafeVelocityAnt(ReferenceMujocoTask):
    identifier, task_type = "SafetyAntVelocity-v1", "velocity"
