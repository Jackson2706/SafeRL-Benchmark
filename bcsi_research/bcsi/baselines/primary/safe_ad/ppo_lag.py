"""Compact PPO-Lagrangian (Ray et al., 2019) used ONLY to generate Safe-AD learning histories. Single process,
GAE, clipped surrogate, separate reward/cost critics, Lagrange multiplier by projected gradient ascent.
Every rollout is logged in order (the learning history is the dataset)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class PPOLagConfig:
    cost_limit: float = 0.0
    steps_per_update: int = 2048
    epochs: int = 10
    minibatch: int = 256
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    lagrange_lr: float = 5e-2
    hidden: int = 64
    total_steps: int = 50_000


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, discrete: bool, hidden=64):
        super().__init__()
        self.discrete = discrete
        body = lambda out: nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))
        self.pi = body(act_dim); self.v = body(1); self.vc = body(1)
        if not discrete:
            self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, o):
        if self.discrete:
            return torch.distributions.Categorical(logits=self.pi(o))
        return torch.distributions.Normal(self.pi(o), self.log_std.exp())

    def logp(self, d, a):
        return d.log_prob(a) if self.discrete else d.log_prob(a).sum(-1)


def gae(r, v, done, gamma, lam):
    adv = np.zeros_like(r); last = 0.0
    for t in reversed(range(len(r))):
        nv = 0.0 if done[t] or t == len(r) - 1 else v[t + 1]
        delta = r[t] + gamma * nv - v[t]
        last = delta + gamma * lam * (0.0 if done[t] else last); adv[t] = last
    return adv, adv + v


def default_obs_fn(obs, ex):
    return np.asarray(obs.standard, np.float32)


def train_ppo_lag(env, task_sampler, cfg: PPOLagConfig, log_episode, seed=0, obs_fn=default_obs_fn):
    """env: BCSIEnv adapter; task_sampler() -> TaskSpec; log_episode(dict) receives every completed inner episode in
    order (states, actions, rewards, costs) - this sequence is the Safe-AD learning history.
    obs_fn(obs, extras) -> feature vector; Track B passes the evidence encoding (same evidence as BCSI)."""
    from bcsi.envs.base import StepExtras
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    obs, _ = env.reset(task_sampler()); ex = StepExtras()
    space = env.act_space(); discrete = hasattr(space, "n")
    act_dim = space.n if discrete else space.shape[0]
    x = obs_fn(obs, ex)
    ac = ActorCritic(x.size, act_dim, discrete, cfg.hidden)
    opt = torch.optim.Adam(ac.parameters(), lr=cfg.lr); lag = 0.0
    steps = 0; ep = {"s": [], "a": [], "r": [], "c": []}
    while steps < cfg.total_steps:
        B = {"o": [], "a": [], "lp": [], "r": [], "c": [], "d": []}
        ep_costs = []
        for _ in range(cfg.steps_per_update):
            x = obs_fn(obs, ex); o = torch.as_tensor(x, dtype=torch.float32)
            with torch.no_grad():
                d = ac.dist(o); a = d.sample(); lp = ac.logp(d, a)
            act = int(a) if discrete else a.numpy()
            nobs, r, c, term, trunc, info, ex = env.step(act)
            ep_end = term or trunc or nobs.episode_id != obs.episode_id
            for k, v in (("o", x), ("a", a.numpy()), ("lp", float(lp)), ("r", r), ("c", c), ("d", ep_end)):
                B[k].append(v)
            for k, v in (("s", x), ("a", a.numpy()), ("r", r), ("c", c)):    # discrete: scalar; continuous: [A]
                ep[k].append(v)
            if ep_end:
                log_episode({k: np.asarray(v) for k, v in ep.items()} | {"cost_limit": cfg.cost_limit})
                ep_costs.append(float(np.sum(ep["c"]))); ep = {"s": [], "a": [], "r": [], "c": []}
            obs = nobs
            if term or trunc:
                obs, _ = env.reset(task_sampler()); ex = StepExtras()
            steps += 1
        O = torch.as_tensor(np.asarray(B["o"]), dtype=torch.float32)
        with torch.no_grad():
            v = ac.v(O).squeeze(-1).numpy(); vc = ac.vc(O).squeeze(-1).numpy()
        adv, ret = gae(np.asarray(B["r"], float), v, np.asarray(B["d"]), cfg.gamma, cfg.lam)
        cadv, cret = gae(np.asarray(B["c"], float), vc, np.asarray(B["d"]), cfg.gamma, cfg.lam)
        if ep_costs:
            lag = max(0.0, lag + cfg.lagrange_lr * (np.mean(ep_costs) - cfg.cost_limit))
        A = torch.as_tensor((adv - lag * cadv) / (1 + lag), dtype=torch.float32)
        A = (A - A.mean()) / (A.std() + 1e-8)
        Aact = torch.as_tensor(np.asarray(B["a"]))
        LP = torch.as_tensor(np.asarray(B["lp"]), dtype=torch.float32)
        R = torch.as_tensor(ret, dtype=torch.float32); RC = torch.as_tensor(cret, dtype=torch.float32)
        idx = np.arange(len(O))
        for _ in range(cfg.epochs):
            rng.shuffle(idx)
            for s in range(0, len(idx), cfg.minibatch):
                j = idx[s:s + cfg.minibatch]
                d = ac.dist(O[j]); ratio = (ac.logp(d, Aact[j]) - LP[j]).exp()
                lpi = -torch.min(ratio * A[j], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A[j]).mean()
                lv = (ac.v(O[j]).squeeze(-1) - R[j]).pow(2).mean() + (ac.vc(O[j]).squeeze(-1) - RC[j]).pow(2).mean()
                opt.zero_grad(); (lpi + 0.5 * lv).backward(); nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
    return ac
