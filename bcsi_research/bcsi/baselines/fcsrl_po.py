"""B6 - FCSRL adapted to partial observations (safety representation learning baseline).

FCSRL (czp16/FCSRL @ d882b910, the user's local copy at the repository root is used unmodified) learns a
cost-aware representation with TD3-Lagrangian. Adaptation (ours, documented): the agent observes a HISTORY STACK of
the Track-A/B observation (k most recent steps, zero-padded at inner-episode starts) plus, in Track B, the evidence
vector of `bcsi.baselines.primary.evidence_matched` (same evidence as BCSI). Single-task FCSRL is trained per
benchmark over the training-task distribution (tasks resampled at outer resets).

Applicability: continuous actions only (TD3). SafeDarkRoom (Discrete(5)) is BLOCKED for B6 - FCSRL's PPO variant
(`ppo_lag_repr.py`) would be a different method; no substitute is run under the FCSRL name.
Status: implemented, statically reviewed, awaiting runtime validation.
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np


class HistoryStackEnv(gym.Env):
    """gymnasium view of a BCSIEnv adapter producing [obs_{t-k+1..t}, evidence_{t-k+1..t}] stacks.
    Cost is returned in info['cost'] (FCSRL's collector reads it there)."""

    def __init__(self, make_adapter, task_sampler, k: int = 8, evidence_fn=None):
        self.make_adapter, self.task_sampler, self.k, self.evidence_fn = make_adapter, task_sampler, k, evidence_fn
        self.adapter = make_adapter()
        obs, _ = self.adapter.reset(task_sampler())
        self._d = len(self._feat(obs, None))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (k * self._d,), np.float32)
        self.action_space = self.adapter.act_space()
        if not isinstance(self.action_space, gym.spaces.Box):
            raise RuntimeError("B6 FCSRL-PO requires continuous actions (SafeDarkRoom is blocked)")
        self.buf = deque(maxlen=k)

    def _feat(self, obs, ex):
        f = [np.asarray(obs.standard, np.float32), np.array([obs.cost_to_go], np.float32)]   # CTG kept (C2)
        if self.evidence_fn is not None:
            from bcsi.envs.base import StepExtras
            f.append(self.evidence_fn(obs, ex or StepExtras()))
        return np.concatenate(f)

    def _stack(self):
        z = [np.zeros(self._d, np.float32)] * (self.k - len(self.buf))
        return np.concatenate(z + list(self.buf))

    def reset(self, seed=None, options=None):
        obs, info = self.adapter.reset(self.task_sampler())      # adapters cache one wrapper per task
        self.buf.clear(); self.buf.append(self._feat(obs, None)); self._ep = obs.episode_id
        return self._stack(), info

    def step(self, action):
        obs, r, c, term, trunc, info, ex = self.adapter.step(action)
        if obs.episode_id != self._ep:             # new inner episode: history resets (FCSRL is episodic)
            self.buf.clear(); self._ep = obs.episode_id
        self.buf.append(self._feat(obs, ex))
        return self._stack(), r, term, trunc, dict(info, cost=c)
