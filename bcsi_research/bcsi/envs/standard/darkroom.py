"""Track A SafeDarkRoom adapter: upstream DarkRoomHard-v0 + CostWrapper, constructed exactly as the upstream
training / test scripts do (crl2_darkroom.py:91-127, test_crl2_darkroom.py:303-340), including
* goals from utils.generate_goals.train_test_goals_darkroom (center-weighted train, remaining-pool test)
* hazard radial sign flip for validation/test environments (-train_radial_alpha)
* path carving (`guranatee_path`), per-reset maps, budget not reset per inner episode (upstream default)
* cost seed = (dynamic | fixed) + index, as upstream.

The adapter adds nothing to observations. `info` is allowlisted. Hidden layout is exposed via OracleView only.
Status: implemented, statically reviewed, awaiting runtime validation.
"""
from __future__ import annotations

import numpy as np

from bcsi.envs.base import BCSIEnv, OracleView, TaskSpec, flatten_standard_obs, StepExtras
from bcsi.envs.standard.upstream import upstream_path
from bcsi.records import Observation
from bcsi.utils.fairness import sanitize_info

UPSTREAM_DEFAULTS = dict(  # q-barrier/crl2_darkroom_config.yaml (identical values in SCARED)
    env_name="DarkRoomHard-v0", grid_size=17, num_train_goals=250, num_test_goals=10, time_limit=30,
    max_inner_episodes=50, seed=42,
    constrained_env_config=dict(cost_seed="dynamic", cost_num=100, cost_cost=0.1, min_cost_to_go=0.1,
                                max_cost_to_go=1.5, empty_radius=1, guranatee_path=True, reset_to_new_cost=True,
                                train_radial_alpha=-0.5, exclude_goal_and_start_from_cost=False))


def task_split(cfg: dict, repo: str = "qbarrier"):
    with upstream_path(repo):
        from utils.generate_goals import train_test_goals_darkroom
        c = cfg["constrained_env_config"]
        tr, te = train_test_goals_darkroom(grid_size=cfg["grid_size"], num_train_goals=cfg["num_train_goals"],
                                           num_test_goals=cfg["num_test_goals"], seed=cfg["seed"],
                                           empty_radius=c["empty_radius"], train_radial_alpha=c["train_radial_alpha"])
    return ([TaskSpec(i, "train", {"goal": g.tolist(), "index": i}) for i, g in enumerate(tr)] +
            [TaskSpec(10_000 + i, "test", {"goal": g.tolist(), "index": i}) for i, g in enumerate(te)])


class StandardDarkRoom(BCSIEnv):
    track = "A"

    def __init__(self, cfg: dict | None = None, repo: str = "qbarrier"):
        self.cfg = cfg or UPSTREAM_DEFAULTS
        self.repo = repo
        self.env = None; self._envs = {}
        self._ep = 0; self._t = 0; self._task = None
        # Q-Barrier's crl2_darkroom.py:37-45 resolves cost_seed "dynamic" to config.seed when `deterministic: true`
        # (its default); SCARED has no such switch.
        self.deterministic = self.cfg.get("deterministic", repo == "qbarrier")

    def _build(self, task: TaskSpec):
        with upstream_path(self.repo):
            import gymnasium as gym
            import envs  # noqa: F401  (registers DarkRoomHard-v0)
            from envs.dark_room.envs.darkroom import CostWrapper
            c = self.cfg["constrained_env_config"]
            base = gym.make(self.cfg["env_name"], goal_pos=np.asarray(task.params["goal"]), size=self.cfg["grid_size"],
                            max_episodes=self.cfg["max_inner_episodes"], time_limit=self.cfg["time_limit"])
            seed = task.params.get("cost_seed")
            if seed is None:
                if c["cost_seed"] == "dynamic":
                    seed = int(self.cfg["seed"]) if self.deterministic else np.random.randint(0, 1_000_000)
                else:
                    seed = int(c["cost_seed"])
            is_val = task.split != "train"
            alpha = -c["train_radial_alpha"] if is_val else c["train_radial_alpha"]
            return CostWrapper(env=base, num=c["cost_num"], cost=c["cost_cost"], seed=seed + task.params["index"],
                               min_cost_to_go=c["min_cost_to_go"], max_cost_to_go=c["max_cost_to_go"],
                               guranatee_path=c["guranatee_path"], reset_to_new_cost=c["reset_to_new_cost"],
                               radial_alpha=alpha,
                               exclude_goal_and_start_from_cost=c.get("exclude_goal_and_start_from_cost", False))

    def reset(self, task: TaskSpec):
        """Outer reset. The wrapper for a task is built ONCE and reset on later outer episodes, as upstream does
        (rebuilding would restart the wrapper's CTG / hazard RNG streams - C2 review)."""
        self._task = task
        if task.task_id not in self._envs:
            self._envs[task.task_id] = self._build(task)
        self.env = self._envs[task.task_id]
        obs, info = self.env.reset()
        self._ep, self._t = 0, 0
        self.outer_episode_id += 1
        return self._obs(obs), sanitize_info(info)

    def _obs(self, obs):
        x = flatten_standard_obs(obs)
        return Observation(t=self._t, episode_id=self._ep, task_id=self._task.task_id, standard=x, ego=x.copy(),
                           cost_to_go=float(obs["cost_to_go"]))

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(int(action))
        cost = float(info.get("cost", 0.0))
        soft = bool(info.get("soft_reset", 0))
        self._t = 0 if soft else self._t + 1
        if soft:
            self._ep += 1
        return self._obs(obs), float(r), cost, bool(term), bool(trunc), sanitize_info(info), StepExtras()

    @property
    def oracle(self) -> OracleView:
        def get():
            cw = self.env
            dr = cw.unwrapped          # SCARED stores the DarkRoom as `env`, Q-Barrier as `_darkroom_env`
            return {"hazards": sorted(cw.high_cost_pos_set), "goal": np.asarray(dr.goal_pos).tolist(),
                    "agent": np.asarray(dr.agent_pos).tolist(), "ctg": cw.current_cost_to_go}
        return OracleView(get)

    def close(self):
        for e in self._envs.values():
            e.close()
        self._envs = {}; self.env = None
