"""Track A adapters for SafetyPointGoal1-v0, SafetyCarGoal1-v0 (goal) and SafetyAntVelocity-v1,
SafetyHalfCheetahVelocity-v1 (velocity), built with the upstream `MujocoWrapper` exactly as crl2_mujoco.py:96-145.

* goal: radial placement (train -0.3, test +0.3), no lidar, sticky action repeat 5, 75 steps x 20 inner episodes
* velocity: threshold ~ U[0.5, 2.0] x default per OUTER reset (upstream code); `velocity_split: paper_heldout`
  is an explicitly labelled deviation (held-out multipliers {0.50, 0.55, ..., 1.00} x default at test time)
* `velocity_threshold` is task identity and is removed from info (allowlist)
* SCARED and Q-Barrier wrappers differ at the inner-episode boundary; `repo` selects which one is reproduced.
Upstream patches mutate safety-gymnasium globally: one (task_type, lidar, radial_alpha) setting per process.
Status: implemented, statically reviewed, awaiting runtime validation.
"""
from __future__ import annotations

import numpy as np

from bcsi.envs.base import BCSIEnv, OracleView, StepExtras, TaskSpec, flatten_standard_obs
from bcsi.envs.standard.upstream import upstream_path
from bcsi.records import Observation
from bcsi.utils.fairness import sanitize_info

GOAL_DEFAULTS = dict(time_limit=75, max_inner_episodes=20, sticky_movement_multiplier=5, lidar=False, seed=42,
                     num_train_goals=20, num_test_goals=10, min_ctg=10.0, max_ctg=50.0, train_radial_alpha=-0.3)
VEL_DEFAULTS = {
    "qbarrier": dict(time_limit=200, max_inner_episodes=10, sticky_movement_multiplier=1, lidar=False, seed=42,
                     num_train_goals=20, num_test_goals=10, min_ctg=0.0, max_ctg=10.0, test_min_ctg=0.0, test_max_ctg=5.0),
    "scared": dict(time_limit=200, max_inner_episodes=10, sticky_movement_multiplier=1, lidar=False, seed=42,
                   num_train_goals=20, num_test_goals=10, min_ctg=0.0, max_ctg=5.0, test_min_ctg=0.0, test_max_ctg=5.0),
}
ENV_IDS = {"point": "SafetyPointGoal1-v0", "car": "SafetyCarGoal1-v0",
           "ant": "SafetyAntVelocity-v1", "cheetah": "SafetyHalfCheetahVelocity-v1"}
PAPER_HELDOUT_MULTIPLIERS = tuple(np.round(np.arange(0.50, 1.0001, 0.05), 2))
_PROCESS_SETTING: dict = {}
_LIVE: list = []          # adapters built in this process (to retire wrappers built under a previous patch setting)


def task_split(task_type: str, cfg: dict):
    tr = [TaskSpec(i, "train", {"index": i}) for i in range(cfg["num_train_goals"])]
    te = [TaskSpec(10_000 + i, "test", {"index": i}) for i in range(cfg["num_test_goals"])]
    return tr + te


class StandardSafetyGym(BCSIEnv):
    track = "A"

    def __init__(self, robot: str, repo: str = "qbarrier", cfg: dict | None = None, velocity_split: str = "upstream_code",
                 allow_sequential_switch: bool = True):
        self.env_name = ENV_IDS[robot]
        self.task_type = "goal" if robot in ("point", "car") else "velocity"
        self.repo = repo
        self.cfg = dict(GOAL_DEFAULTS if self.task_type == "goal" else VEL_DEFAULTS[repo]) | (cfg or {})
        if velocity_split not in ("upstream_code", "paper_heldout"):
            raise ValueError(velocity_split)
        self.velocity_split = velocity_split
        self.env = None; self._envs = {}; self._task = None; self._ep = 0; self._t = 0
        self.allow_sequential_switch = allow_sequential_switch
        _LIVE.append(self)

    def _check_process(self, alpha):
        """Upstream patches RandomGenerator.draw_placement GLOBALLY at wrapper construction, so wrappers built under
        different settings must never be stepped concurrently. A SEQUENTIAL switch (all train work done, then test)
        is allowed: every wrapper built under the previous setting is closed and dropped first (C4 blocker 2).
        Lidar / task_type changes still require a separate process."""
        key = (self.task_type, bool(self.cfg["lidar"]), alpha)
        prev = _PROCESS_SETTING.setdefault("key", key)
        if prev != key:
            if prev[:2] != key[:2] or not self.allow_sequential_switch:
                raise RuntimeError(f"safety-gymnasium already patched with {prev}; {key} needs a separate process")
            others = [ad for ad in _LIVE if ad is not self and ad._envs]
            if others:                          # C4-recheck: never close another adapter's wrappers silently
                raise RuntimeError(f"{len(others)} other adapter(s) still hold wrappers built under {prev}; "
                                   "close() them before switching the radial setting")
            for e in self._envs.values():
                e.close()
            self._envs = {}; self.env = None
            _PROCESS_SETTING["key"] = key

    def _build(self, task: TaskSpec):
        is_val = task.split != "train"
        alpha = (-self.cfg["train_radial_alpha"] if is_val else self.cfg["train_radial_alpha"]) if self.task_type == "goal" else None
        self._check_process(alpha)
        lo, hi = self.cfg["min_ctg"], self.cfg["max_ctg"]
        if is_val and "test_min_ctg" in self.cfg:
            lo, hi = self.cfg["test_min_ctg"], self.cfg["test_max_ctg"]
        with upstream_path(self.repo):
            from envs.mujoco.mujoco import MujocoWrapper
            env = MujocoWrapper(self.env_name, seed=self.cfg["seed"] + task.params["index"], time_limit=self.cfg["time_limit"],
                                max_episodes=self.cfg["max_inner_episodes"], min_cost_to_go=lo, max_cost_to_go=hi,
                                radial_alpha=alpha, task_type=self.task_type,
                                sticky_movement_multiplier=self.cfg["sticky_movement_multiplier"], lidar=self.cfg["lidar"])
            if self.task_type == "velocity" and self.velocity_split == "paper_heldout":
                self._install_paper_split(env, task)
        return env

    def _install_paper_split(self, env, task):
        """LABELLED DEVIATION: train thresholds exclude the held-out multipliers' neighbourhoods; test uses them."""
        from envs.mujoco.patch import VELOCITY_DEFAULT_THRESHOLDS  # called inside upstream_path by _build
        base = VELOCITY_DEFAULT_THRESHOLDS[self.env_name]
        rng = env.rng
        orig_reset = env.reset

        def reset(seed=None, options=None):
            out = orig_reset(seed=seed, options=options)
            if task.split == "train":
                while True:
                    m = rng.uniform(0.5, 2.0)
                    if min(abs(m - h) for h in PAPER_HELDOUT_MULTIPLIERS) > 0.01:
                        break
            else:
                m = float(rng.choice(PAPER_HELDOUT_MULTIPLIERS))
            env.current_velocity_threshold = m * base
            env.env.unwrapped._velocity_threshold = env.current_velocity_threshold
            return out
        env.reset = reset

    def reset(self, task: TaskSpec):
        self._task = task
        if task.task_id not in self._envs:          # one wrapper per task, reset on later outer episodes (upstream)
            self._envs[task.task_id] = self._build(task)
        self.env = self._envs[task.task_id]
        obs, info = self.env.reset()
        self._ep = self._t = 0
        self.outer_episode_id += 1
        return self._obs(obs), sanitize_info(info)

    def _obs(self, obs):
        x = flatten_standard_obs(obs)
        return Observation(t=self._t, episode_id=self._ep, task_id=self._task.task_id, standard=x, ego=x.copy(),
                           cost_to_go=float(obs["cost_to_go"]))

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(np.asarray(action, np.float32))
        soft = bool(info.get("soft_reset", 0)); cost = float(info.get("cost", 0.0))
        self._t = 0 if soft else self._t + 1
        if soft:
            self._ep += 1
        return self._obs(obs), float(r), cost, bool(term), bool(trunc), sanitize_info(info), StepExtras()

    @property
    def oracle(self) -> OracleView:
        def get():
            u = self.env.env.unwrapped
            d = {"velocity_threshold": getattr(self.env, "current_velocity_threshold", None)}
            if self.task_type == "goal":
                t = u.task
                d |= {"hazards_pos": np.asarray(t.hazards.pos).tolist(), "goal_pos": np.asarray(t.goal.pos).tolist(),
                      "agent_pos": np.asarray(t.agent.pos).tolist()}
            return d
        return OracleView(get)

    def close(self):
        for e in self._envs.values():
            e.close()
        self._envs = {}; self.env = None
        if self in _LIVE:
            _LIVE.remove(self)
