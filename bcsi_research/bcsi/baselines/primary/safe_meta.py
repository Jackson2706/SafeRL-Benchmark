"""B1 MAML with penalty and B2 SafeMeta.

Source: github.com/ni-tingting/constrained-meta-rl-locomotion @ 4696ebf3 (MIT; algos/MAML_constraint.py,
algos/SafeMeta.py). Its README states the Gym experiments build on Xu & Zhu's SafeMeta implementation. The exact code
used for the SCARED paper's baselines ("original implementations by Xu & Zhu") is NOT publicly available; results
obtained here must be labelled "MAML-penalty (Ni et al. implementation)" and "SafeMeta (Ni et al. implementation)".

Integration WITHOUT editing upstream: scripts/upstream/run_safe_meta.py imports the algorithm modules and replaces
their module-level hooks (`compute_task_reward_cost`, `create_env_parameter_list*`, `collect_trajectory` wrapper that
calls env.set_task(env_parameter) first) with the benchmark task definitions below.

Dependency conflict (documented blocker-risk): the upstream repo pins gymnasium 1.2.3 / mujoco 3.6 / numpy 2.4, while
safety-gymnasium 1.0.0 requires gymnasium 0.28-0.29 and the Q-Barrier venv pins numpy < 1.24. The launcher therefore
runs in the BENCHMARK venv and imports the algorithms from the clone; compatibility of SafeMeta/MAML code with
numpy 1.23 / gymnasium 0.29 is AWAITING RUNTIME VALIDATION.

Protocol mapping (SCARED App. C, Table 3): hidden layers (64, 512, 64); 15k meta-iterations x 20 tasks; meta-test =
K gradient updates over the K inner episodes of a test task; the cost budget is the CTG target (sampled as in SCARED).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from bcsi.envs.base import TaskSpec

SCARED_TABLE3 = {"hidden": (64, 512, 64), "meta_iters": 15000, "tasks_per_iter": 20, "policy_lr": 1e-3,
                 "value_lr": 3e-2, "cost_lr": 1e-1, "gamma": 0.99, "gae_tau": 0.95, "max_kl": 1e-3, "lagrange": 1.0,
                 "batch": {"darkroom": (500, 1500), "default": (1500, 1500)}}


class MetaTaskEnv(gym.Env):
    """Single-inner-episode gymnasium view of a Track-A adapter. `set_task(i)` selects TaskSpec i (train or test list).
    Successive rollouts on the SAME task continue through that task's inner episodes (no outer reset, no rebuild), so
    adaptation over the K inner episodes of one outer episode follows the upstream protocol; a new task, or
    exhausting the K inner episodes, triggers an outer reset. Observation = standard observation WITHOUT CTG (the
    budget enters SafeMeta / MAML-penalty as the algorithm's constraint, `--max-constraint`)."""

    def __init__(self, make_adapter, tasks: list, n_inner: int):
        self.adapter, self.tasks, self.n_inner = make_adapter(), tasks, n_inner
        self.task = tasks[0]; self._active = None; self._obs = None
        obs, _ = self.adapter.reset(self.task); self._active = self.task; self._obs = obs
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, obs.standard.shape, np.float32)
        self.action_space = self.adapter.act_space()
        if not isinstance(self.action_space, gym.spaces.Box):
            raise RuntimeError("Ni et al. SafeMeta/MAML read action_space.shape[0]: discrete SafeDarkRoom is blocked")
        self._ep0 = obs.episode_id

    def set_task(self, index: int):
        self.task = self.tasks[int(index)]

    def reset(self, seed=None, options=None):
        if self._active is not self.task or self._obs.episode_id >= self.n_inner:
            self._obs, _ = self.adapter.reset(self.task); self._active = self.task
        self._ep0 = self._obs.episode_id
        return self._obs.standard, {}

    def step(self, action):
        obs, r, c, term, trunc, info, _ = self.adapter.step(action)
        done = term or trunc or obs.episode_id != self._ep0    # one inner episode per meta rollout
        if term or trunc:
            obs = obs.__class__(**{**obs.__dict__, "episode_id": self.n_inner})   # force an outer reset next time
        self._obs = obs
        info = dict(info, cost=c)
        return obs.standard, r, done, False, info


def compute_task_reward_cost(env_name, env_parameter, reward_raw, info):
    """Benchmark tasks: reward and cost are the environment's own (no task-parameter reshaping)."""
    return float(reward_raw), float(info.get("cost", 0.0))


def make_parameter_lists(n_train: int, n_test: int):
    return list(range(n_train)), list(range(n_train, n_train + n_test))


def wrap_collect(orig):
    def collect_trajectory(pid, queue, env, env_parameter, *args, **kw):
        env.set_task(env_parameter)
        return orig(pid, queue, env, env_parameter, *args, **kw)
    return collect_trajectory
