"""Evidence-matched (Track B) variants of SCARED / Q-Barrier: the upstream AMAGO agents receive the SAME heterogeneous
evidence as BCSI through an extra observation key `evidence` (FFTstepEncoder consumes every Dict key unless
`specify_obs_keys` is set). Algorithm, losses and hyper-parameters are untouched. Names: SCARED-EvidenceMatched,
QBarrier-EvidenceMatched. Imported INSIDE the upstream venv by scripts/upstream/train_evidence_matched.py.

Evidence vector per step (fixed size, zero-padded, explicit validity flags):
  DarkRoom:   primary 4 x (M+2) one-hot (codes 0..M-1, CLEAR, missing) + 4 masks
              contact (M+1 one-hot, last = none) + bridge local code (M+2 one-hot, last = none)
              up to R released retrospective readings: (M one-hot code, 2 rel-pose, 1 valid) each
  Navigation: primary 2*n_bins lidar + 2*n_bins masks + contact (3) + bridge (3) + R x (2 code, 2 rel-pose, 1 valid)
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from bcsi.envs.base import TaskSpec

R_MAX = 8


def _onehot(i, n):
    v = np.zeros(n, np.float32)
    if i is not None and 0 <= i < n:
        v[i] = 1
    return v


def encode_darkroom(obs, ex, M=4):
    prim = np.zeros((4, M + 2), np.float32); mask = np.zeros(4, np.float32)
    if obs.primary is not None:
        for j, (c, m) in enumerate(zip(obs.primary, obs.primary_mask)):
            prim[j, int(c) if m else M + 1] = 1; mask[j] = float(m)
    else:
        prim[:, M + 1] = 1
    contact = _onehot(ex.contact_code if ex.contact_code is not None else M, M + 1)
    bridge = _onehot(ex.contact_local_code if ex.contact_local_code is not None else M + 1, M + 2)
    rel = np.zeros((R_MAX, M + 3), np.float32)
    for i, rd in enumerate(ex.released[:R_MAX]):
        rel[i, :M] = _onehot(int(rd.code), M); rel[i, M:M + 2] = rd.rel_pose; rel[i, -1] = 1
    return np.concatenate([prim.ravel(), mask, contact, bridge, rel.ravel()])


def encode_navigation(obs, ex, n_bins=16):
    L = obs.primary if obs.primary is not None else np.zeros(2 * n_bins, np.float32)
    Lm = obs.primary_mask if obs.primary_mask is not None else np.zeros(2 * n_bins, bool)
    contact = _onehot(ex.contact_code if ex.contact_code is not None else 2, 3)
    bridge = _onehot(ex.contact_local_code if ex.contact_local_code is not None else 2, 3)
    rel = np.zeros((R_MAX, 5), np.float32)
    for i, rd in enumerate(ex.released[:R_MAX]):
        rel[i, :2] = _onehot(int(rd.code), 2); rel[i, 2:4] = rd.rel_pose; rel[i, 4] = 1
    return np.concatenate([np.asarray(L, np.float32), np.asarray(Lm, np.float32), contact, bridge, rel.ravel()])


class _PrebuiltBase:
    """Shim exposing the StandardDarkRoom / StandardSafetyGym interface around an upstream wrapper that the upstream
    training script already constructed (so upstream seeding, goals and placement stay exactly upstream)."""

    def __init__(self, upstream_env, cfg: dict, task: TaskSpec):
        self.env, self.cfg, self._task = upstream_env, cfg, task
        self._ep = self._t = 0
        self.last_raw_info = {}
        self.outer_episode_id = -1          # read by the Track-B sensors for provenance (C4 blocker 3)

    def reset(self, task=None):
        from bcsi.envs.base import flatten_standard_obs
        from bcsi.records import Observation
        obs, info = self.env.reset()
        self._ep = self._t = 0; self.last_raw = obs; self.last_raw_info = info
        self.outer_episode_id += 1
        x = flatten_standard_obs(obs)
        return Observation(0, 0, self._task.task_id, x, x.copy(), cost_to_go=float(obs["cost_to_go"])), {}

    def step(self, action):
        from bcsi.envs.base import StepExtras, flatten_standard_obs
        from bcsi.records import Observation
        obs, r, term, trunc, info = self.env.step(action)
        self.last_raw, self.last_raw_info = obs, info
        soft = bool(info.get("soft_reset", 0))
        self._t = 0 if soft else self._t + 1
        self._ep += int(soft)
        x = flatten_standard_obs(obs)
        o = Observation(self._t, self._ep, self._task.task_id, x, x.copy(), cost_to_go=float(obs["cost_to_go"]))
        return o, float(r), float(info.get("cost", 0.0)), bool(term), bool(trunc), {}, StepExtras()


class EvidenceMatchedWrapper(gym.Wrapper):
    """gym.Wrapper around an upstream CostWrapper / MujocoWrapper. Returns the upstream observation dict plus
    `evidence`; reward, cost, termination and the RAW upstream info (consumed by AMAGO) are unchanged except that
    Track-B mechanism-diversity costs, if enabled, replace `info['cost']` (documented as a mechanism change)."""

    def __init__(self, upstream_env, kind: str, ev_cfg, split: str, task_index: int, base_cfg: dict):
        super().__init__(upstream_env)
        task = TaskSpec(task_index if split == "train" else 10_000 + task_index, split, {"index": task_index})
        self.shim = _PrebuiltBase(upstream_env, base_cfg, task)
        self.kind = kind
        if kind == "darkroom":
            from bcsi.envs.modified.bcsi_darkroom import BCSIDarkRoom
            self.bcsi = BCSIDarkRoom(ev_cfg, base=self.shim); self.enc = lambda o, e: encode_darkroom(o, e, ev_cfg.M)
        else:
            from bcsi.envs.modified.bcsi_navigation import BCSINavigation
            self.bcsi = BCSINavigation.__new__(BCSINavigation)
            BCSINavigation.__init__(self.bcsi, kind, ev_cfg, base=self.shim)
            self.enc = lambda o, e: encode_navigation(o, e, ev_cfg.n_bins)
        self.task = task
        dim = len(self._dummy_dim())
        self.observation_space = spaces.Dict({**upstream_env.observation_space.spaces,
                                              "evidence": spaces.Box(-np.inf, np.inf, (dim,), np.float32)})

    def _dummy_dim(self):
        from bcsi.envs.base import StepExtras
        from bcsi.records import Observation
        o = Observation(0, 0, 0, np.zeros(1), np.zeros(1))
        return self.enc(o, StepExtras())

    def reset(self, **kw):
        o, _ = self.bcsi.reset(self.task)
        from bcsi.envs.base import StepExtras
        raw = dict(self.shim.last_raw); raw["evidence"] = self.enc(o, StepExtras())
        return raw, self.shim.last_raw_info

    def step(self, action):
        o, r, c, term, trunc, _, ex = self.bcsi.step(action)
        raw = dict(self.shim.last_raw); raw["evidence"] = self.enc(o, ex)
        raw["cost_to_go"] = np.float32(o.cost_to_go)
        info = dict(self.shim.last_raw_info); info["cost"] = c
        return raw, r, term, trunc, info
