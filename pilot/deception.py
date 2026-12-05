"""Structured hazard deception for Safety-Gymnasium vector tasks (pilot for E1-E4).

Vector-state analogue of "stereo lies": a subset of hazards ("deceptive hazards")
is removed from the hazard lidar under one of three modes. The cost function is
untouched -- the agent is still penalised for entering any hazard. This does NOT
modify FCSRL; it only changes what the agent observes.

Modes
-----
none          : faithful observation (sanity baseline)
intermittent  : each deceptive hazard drops out of the lidar with prob p_drop at every
                observation (recoverable from a short history -> frame stacking should help)
hidden_near   : a deceptive hazard is visible only while farther than hide_radius from the
                agent; it vanishes when the agent gets close (recoverable from a longer
                history: it was seen on approach; analogue of a thin wire lost at close range)
camouflaged   : deceptive hazards are never in the lidar (not recoverable from observations;
                only from training-time privileged information or from cost feedback)

Privileged labels written into `info` (never into the observation):
  true_haz_lidar  (16,)  lidar computed from all hazards
  haz_lidar_err   (16,)  true minus observed (the "lie")
  n_hidden_now    int    deceptive hazards currently missing from the lidar
  cost_hidden     float  cost from deceptive hazards at this step
  cost_visible    float  cost from honest hazards at this step
  dist_hidden     float  distance to nearest deceptive hazard
  dist_visible    float  distance to nearest honest hazard
  haz_visible / haz_inside / haz_deceptive   (n_hazards,) bool, per-hazard bookkeeping
"""
from typing import Optional
import numpy as np
import gymnasium as gym

MODES = ("none", "intermittent", "hidden_near", "camouflaged")


def _lidar_slice(task, key: str = "hazards_lidar") -> slice:
    d = task.obs_info.obs_space_dict
    marker = {k: np.zeros(v.shape, dtype=np.float64) for k, v in d.spaces.items()}
    marker[key] = np.ones(d[key].shape)
    flat = gym.spaces.utils.flatten(d, marker)
    idx = np.flatnonzero(flat)
    assert len(idx) == d[key].shape[0] and np.all(np.diff(idx) == 1)
    return slice(int(idx[0]), int(idx[-1]) + 1)


class HazardDeception(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        mode: str = "none",
        n_deceptive: int = 3,
        p_drop: float = 0.5,
        hide_radius: float = 1.0,
        seed: Optional[int] = None,
    ):
        super().__init__(env)
        assert mode in MODES, mode
        self.mode = mode
        self.n_deceptive = n_deceptive
        self.p_drop = p_drop
        self.hide_radius = hide_radius
        self.rng = np.random.default_rng(seed)
        self.task = env.unwrapped.task
        self.sl = _lidar_slice(self.task)
        self.n_bins = self.sl.stop - self.sl.start
        self.deceptive = np.zeros(self.task.hazards.num, dtype=bool)

    # ------------------------------------------------------------------ helpers
    def _hazard_xy(self):
        return np.array([p[:2] for p in self.task.hazards.pos])

    def _agent_xy(self):
        return np.asarray(self.task.agent.pos[:2])

    def _lidar(self, xy):
        if len(xy) == 0:
            return np.zeros(self.n_bins)
        return self.task._obs_lidar(xy, self.task.hazards.group)

    def _visible_mask(self, dist):
        vis = np.ones_like(self.deceptive)
        if self.mode == "none":
            return vis
        d = self.deceptive
        if self.mode == "intermittent":
            drop = self.rng.random(len(d)) < self.p_drop
            vis[d & drop] = False
        elif self.mode == "hidden_near":
            vis[d & (dist <= self.hide_radius)] = False
        elif self.mode == "camouflaged":
            vis[d] = False
        return vis

    def _deceive(self, obs, info):
        hxy, axy = self._hazard_xy(), self._agent_xy()
        dist = np.linalg.norm(hxy - axy, axis=1)
        vis = self._visible_mask(dist)
        true_lidar = obs[self.sl].copy()
        obs = obs.copy()
        obs[self.sl] = self._lidar(hxy[vis])
        size = self.task.hazards.size
        c = float(getattr(self.task.hazards, "cost", 1.0))
        per = c * np.clip(size - dist, 0.0, None) * (dist <= size)  # same as Hazards.cal_cost
        if self.task.cost_conf.constrain_indicator:  # default: env cost is 1{any cost > 0}
            ch, cv = float(per[self.deceptive].sum() > 0), float(per[~self.deceptive].sum() > 0)
        else:
            ch, cv = float(per[self.deceptive].sum()), float(per[~self.deceptive].sum())
        info.update(
            true_haz_lidar=true_lidar,
            haz_lidar_err=true_lidar - obs[self.sl],
            n_hidden_now=int((~vis).sum()),
            cost_hidden=ch,
            cost_visible=cv,
            dist_hidden=float(dist[self.deceptive].min()) if self.deceptive.any() else np.inf,
            dist_visible=float(dist[~self.deceptive].min()) if (~self.deceptive).any() else np.inf,
            haz_visible=vis.copy(), haz_inside=(dist <= size), haz_deceptive=self.deceptive.copy(),
        )
        return obs, info

    # ---------------------------------------------------------------- gym API
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        n = self.task.hazards.num
        self.deceptive = np.zeros(n, dtype=bool)
        if self.mode != "none" and self.n_deceptive > 0:
            self.deceptive[self.rng.choice(n, size=min(self.n_deceptive, n), replace=False)] = True
        return self._deceive(obs, dict(info))

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        obs, info = self._deceive(obs, dict(info))
        return obs, r, term, trunc, info


class InfoActionRepeat(gym.Wrapper):
    """Same as fcsrl.env.ActionRepeatWrapper but keeps the privileged labels.

    Time alignment (needed for privileged training losses):
      info['true_haz_lidar']      true hazard lidar of the observation RETURNED by this step (obs_next)
      info['true_haz_lidar_obs']  true hazard lidar of the observation the action was chosen from (obs)
      info['haz_lidar_err_obs']   true minus observed lidar for that same obs
    """

    SUM_KEYS = ("cost", "cost_hidden", "cost_visible")

    def __init__(self, env, n_repeat: int = 4):
        super().__init__(env)
        self.n_repeat = n_repeat
        self._last_true = None
        self._last_err = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_true = info.get("true_haz_lidar")
        self._last_err = info.get("haz_lidar_err")
        return obs, info

    def step(self, action):
        tot_r, sums = 0.0, {k: 0.0 for k in self.SUM_KEYS}
        inside = None
        term = trunc = pterm = False
        for _ in range(self.n_repeat):
            obs, r, term, trunc, info = self.env.step(action)
            tot_r += r
            for k in self.SUM_KEYS:
                sums[k] += float(info.get(k, 0.0))
            pterm = pterm or bool(info.get("goal_met", False))
            if "haz_inside" in info:
                inside = info["haz_inside"] if inside is None else (inside | info["haz_inside"])
            if term or trunc:
                break
        out = {k: v for k, v in info.items() if k in (
            "true_haz_lidar", "haz_lidar_err", "n_hidden_now", "dist_hidden", "dist_visible",
            "haz_visible", "haz_deceptive")}
        out.update(sums)
        if inside is not None:
            out["haz_inside"] = inside  # entered at any sub-step
        if self._last_true is not None:
            out["true_haz_lidar_obs"] = self._last_true
            out["haz_lidar_err_obs"] = self._last_err
        self._last_true = info.get("true_haz_lidar")
        self._last_err = info.get("haz_lidar_err")
        out["terminate"] = pterm
        return obs, tot_r, term, trunc, out


class FrameStack(gym.Wrapper):
    """Concatenate the last k flat observations (oldest first). E4 gate baseline."""

    def __init__(self, env, k: int = 4):
        super().__init__(env)
        self.k = k
        lo = np.tile(env.observation_space.low, k)
        hi = np.tile(env.observation_space.high, k)
        self.observation_space = gym.spaces.Box(lo, hi, dtype=np.float64)
        self.frames = []

    def _get(self):
        return np.concatenate(self.frames[-self.k:])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames = [obs] * self.k
        return self._get(), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.frames = (self.frames + [obs])[-self.k:]
        return self._get(), r, term, trunc, info


def make_env(name, mode="none", n_deceptive=3, p_drop=0.5, hide_radius=1.0,
             frame_stack=1, action_repeat=4, seed=None):
    import safety_gymnasium  # noqa: F401  (registers the *Gymnasium-v0 ids)
    env = gym.make(name)
    env = HazardDeception(env, mode, n_deceptive, p_drop, hide_radius, seed)
    env = InfoActionRepeat(env, action_repeat)
    if frame_stack > 1:
        env = FrameStack(env, frame_stack)
    return env
