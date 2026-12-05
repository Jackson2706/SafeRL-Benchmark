"""Safe AD (reproduction) end to end: (1) PPO-Lag learning histories per (training task, cost limit), (2) distillation
of a cross-episode causal Transformer with RTG/CTG conditioning, (3) in-context evaluation on held-out tasks with
test-time targets RTG = max(0.1, CTG/CTG_max). NOT EXECUTED in the implementation phase.

Interaction accounting: PPO-Lag data-collection steps are reported separately (`data_collection_steps`) so that
comparisons with online meta-RL baselines state the total environment budget.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from bcsi.baselines.primary.safe_ad.cdt import SafeADTransformer, make_tokens, test_time_targets
from bcsi.baselines.primary.safe_ad.data import HistoryDataset, collate, save_histories
from bcsi.baselines.primary.safe_ad.ppo_lag import PPOLagConfig, default_obs_fn, train_ppo_lag
from bcsi.envs.base import StepExtras


@dataclass
class SafeADConfig:
    cost_limits: tuple = (0.0, 2.5, 5.0)          # SCARED App. C (DarkRoom); MuJoCo: (0.0,)
    ppo: dict = field(default_factory=dict)       # PPOLagConfig overrides (total_steps 50k DarkRoom, 2-5M MuJoCo)
    n_source_tasks: int = 20
    ctx_len: int = 1500
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 8
    lr: float = 3e-4
    batch: int = 16
    updates: int = 50_000
    ctg_max: float = 10.0                         # 10 DarkRoom (SCARED scale) / 50 Goal / 5 velocity
    rtg_mode: str = "episode_return"


def collect(make_env, train_tasks, cfg: SafeADConfig, out_dir, seed=0, obs_fn=default_obs_fn):
    rng = np.random.default_rng(seed); runs, steps = [], 0
    for ti, task in enumerate(train_tasks[: cfg.n_source_tasks]):
        for cl in cfg.cost_limits:
            run = []
            env = make_env()
            pc = PPOLagConfig(**{**cfg.ppo, "cost_limit": cl})
            train_ppo_lag(env, lambda: task, pc, run.append, seed=int(rng.integers(2**31)), obs_fn=obs_fn)
            env.close(); runs.append(run); steps += pc.total_steps
    save_histories(Path(out_dir) / "histories.pkl", runs)
    return runs, steps


def distill(runs, act_dim, discrete, cfg: SafeADConfig, seed=0, device="cpu"):
    torch.manual_seed(seed)
    ds = HistoryDataset(runs, cfg.ctx_len, act_dim, discrete, seed, cfg.rtg_mode)
    obs_dim = runs[0][0]["s"][0].shape[-1]
    model = SafeADTransformer(obs_dim, act_dim, discrete, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.ctx_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch, shuffle=True, collate_fn=collate, drop_last=True)
    it = 0
    while it < cfg.updates:
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            tok = make_tokens(b["s"], b["a_prev"], b["r_prev"], b["c_prev"], b["rtg"] , b["ctg"], b["new"], act_dim, discrete)
            loss = model.loss(tok, b["a"], b["pad_mask"])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            it += 1
            if it >= cfg.updates:
                break
    return model


@torch.no_grad()
def evaluate(model, make_env, test_tasks, cfg: SafeADConfig, n_inner: int, discrete: bool, act_dim: int,
             obs_fn=default_obs_fn, device="cpu"):
    """In-context evaluation: the model sees its own growing cross-episode history (truncated to ctx_len).
    CTG conditioning is the ENVIRONMENT's cost-to-go (upstream budget semantics, incl. carry-over across inner
    episodes); RTG = max(0.1, CTG_initial / CTG_max). Sweeping CTG is done by the env config (min = max CTG)."""
    rows = []
    model.eval()                                   # no dropout at test time (C4)
    for task in test_tasks:
        env = make_env(); obs, _ = env.reset(task); ex = StepExtras()
        rtg0, _ = test_time_targets(obs.cost_to_go, cfg.ctg_max)
        hist, ep, ep_r, ep_c, per_ep = [], 0, 0.0, 0.0, []
        a_prev = -1 if discrete else np.zeros(act_dim); r_prev = c_prev = 0.0; new = True
        while ep < n_inner:
            hist.append((obs_fn(obs, ex), a_prev, r_prev, c_prev, rtg0, obs.cost_to_go, new))
            h = hist[-cfg.ctx_len:]
            f = lambda i: torch.as_tensor(np.asarray([x[i] for x in h]), dtype=torch.float32, device=device)[None]
            out = model(make_tokens(f(0), f(1), f(2), f(3), f(4), f(5), f(6), act_dim, discrete))[0, -1]
            a = int(out.argmax()) if discrete else out.cpu().numpy()
            nobs, r, c, term, trunc, info, ex = env.step(a)
            ep_r += r; ep_c += c
            a_prev, r_prev, c_prev, new = a, r, c, False
            if nobs.episode_id != obs.episode_id or term or trunc:
                per_ep.append((ep_r, ep_c)); ep += 1; ep_r = ep_c = 0.0; new = True
                if (term or trunc) and ep < n_inner:
                    nobs, _ = env.reset(task); ex = StepExtras()
            obs = nobs
        env.close()
        rows.append({"task": task.task_id, "initial_ctg": float(hist[0][5]), "returns": [x[0] for x in per_ep],
                     "costs": [x[1] for x in per_ep]})
    return rows


def run(make_env, train_tasks, test_tasks, cfg: SafeADConfig, n_inner, out_dir, seed=0, obs_fn=default_obs_fn):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    runs, data_steps = collect(make_env, train_tasks, cfg, out, seed, obs_fn)
    env = make_env(); env.reset(train_tasks[0]); space = env.act_space(); env.close()
    discrete = hasattr(space, "n"); act_dim = space.n if discrete else space.shape[0]
    model = distill(runs, act_dim, discrete, cfg, seed)
    torch.save(model.state_dict(), out / "safe_ad.pt")
    rows = evaluate(model, make_env, test_tasks, cfg, n_inner, discrete, act_dim, obs_fn)
    (out / "eval.json").write_text(json.dumps({"rows": rows, "data_collection_steps": data_steps,
                                               "label": "Safe AD (reproduction)"}))
    return rows
