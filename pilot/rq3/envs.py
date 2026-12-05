"""RQ3 env: pilot.deception plus a 'realizable' privileged lidar.

real_haz_lidar = lidar of every hazard that is visible now OR was visible in the observed
lidar within the last `window` agent steps. It is the most a K-frame history could reveal,
so a teacher trained on it is realizable by a history student (cf. teacher-student
realizability). pilot/deception.py is not modified: we subclass and read its info.

Time alignment matches InfoActionRepeat:
  real_haz_lidar      belongs to the observation returned by this step (obs_next)
  real_haz_lidar_obs  belongs to the observation the action was chosen from (obs)
"""
import numpy as np
import gymnasium as gym
from pilot.deception import HazardDeception, InfoActionRepeat, FrameStack


class HazardDeceptionR(HazardDeception):
    def __init__(self, env, *args, window_substeps: int = 64, **kw):
        super().__init__(env, *args, **kw)
        self.window = window_substeps
        self._t = 0
        self._last_vis = None
        self.last_real = None

    def _deceive(self, obs, info):
        obs, info = super()._deceive(obs, info)
        vis = info['haz_visible']
        if self._last_vis is None or len(self._last_vis) != len(vis):
            self._last_vis = np.full(len(vis), -10 ** 9)
        self._last_vis[vis] = self._t
        known = (self._t - self._last_vis) <= self.window
        self.last_real = self._lidar(self._hazard_xy()[known])
        info['real_haz_lidar'] = self.last_real
        self._t += 1
        return obs, info

    def reset(self, **kwargs):
        self._t = 0
        self._last_vis = None
        return super().reset(**kwargs)


class InfoActionRepeatR(InfoActionRepeat):
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._last_real = self.env.last_real
        return obs, info

    def step(self, action):
        obs, r, term, trunc, out = super().step(action)
        out['real_haz_lidar_obs'] = self._last_real
        out['real_haz_lidar'] = self.env.last_real
        self._last_real = self.env.last_real
        return obs, r, term, trunc, out


def make_env_rq3(name, mode="none", n_deceptive=3, p_drop=0.5, hide_radius=1.0,
                 frame_stack=1, action_repeat=4, seed=None, real_window=16):
    import safety_gymnasium  # noqa: F401
    env = gym.make(name)
    env = HazardDeceptionR(env, mode, n_deceptive, p_drop, hide_radius, seed,
                           window_substeps=real_window * action_repeat)
    env = InfoActionRepeatR(env, action_repeat)
    if frame_stack > 1:
        env = FrameStack(env, frame_stack)
    return env
