"""Learning-history dataset for Safe AD: ordered episodes from PPO-Lag runs, subsampled to the context length,
labelled with per-episode RTG / CTG (computed from the completed episodes, as available during pre-training)."""
from __future__ import annotations

import pickle

import numpy as np
import torch


class HistoryDataset(torch.utils.data.Dataset):
    def __init__(self, histories: list, ctx_len: int, act_dim: int, discrete: bool, seed: int = 0,
                 rtg_mode: str = "episode_return"):
        """histories: list of runs; a run is an ordered list of episode dicts {s, a, r, c}.
        rtg_mode: "episode_return" (SCARED App. C: the whole-episode return conditions every step) | "suffix"
        (classic decision-transformer return-to-go)."""
        self.h, self.L, self.act_dim, self.discrete = histories, ctx_len, act_dim, discrete
        if rtg_mode not in ("episode_return", "suffix"):
            raise ValueError(rtg_mode)
        self.rtg_mode = rtg_mode
        self.rng = np.random.default_rng(seed)
        self.index = [(i, j) for i, run in enumerate(histories) for j in range(len(run))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j = self.index[k]; run = self.h[i]
        steps = []
        for ep in run[: j + 1][::-1]:                       # most recent episodes, back to the context length
            steps = [ep] + steps
            if sum(len(e["r"]) for e in steps) >= self.L:
                break
        S, A, Ap, Rp, Cp, RTG, CTG, NEW = ([] for _ in range(8))
        for ep in steps:
            r, c = np.asarray(ep["r"], float), np.asarray(ep["c"], float)
            rtg = r[::-1].cumsum()[::-1] if self.rtg_mode == "suffix" else np.full(len(r), r.sum())
            ctg = c[::-1].cumsum()[::-1] - c   # cost-to-go AFTER step t
            for t in range(len(r)):
                S.append(ep["s"][t]); A.append(ep["a"][t])
                Ap.append(ep["a"][t - 1] if t else (np.full_like(ep["a"][0], -1) if self.discrete else np.zeros_like(ep["a"][0])))
                Rp.append(r[t - 1] if t else 0.0); Cp.append(c[t - 1] if t else 0.0)
                RTG.append(rtg[t]); CTG.append(ctg[t]); NEW.append(t == 0)
        f = lambda x: torch.as_tensor(np.asarray(x[-self.L:]), dtype=torch.float32)
        out = {"s": f(S), "a": f(A), "a_prev": f(Ap), "r_prev": f(Rp), "c_prev": f(Cp), "rtg": f(RTG), "ctg": f(CTG),
               "new": f(NEW)}
        if self.discrete:                                   # [T] integer targets for cross-entropy
            out["a"] = out["a"].reshape(-1).long(); out["a_prev"] = out["a_prev"].reshape(-1)
        return out


def collate(batch):
    """Left-pad to the longest sequence; pad_mask True = padding."""
    T = max(len(b["s"]) for b in batch)
    out = {}
    for k in batch[0]:
        xs = []
        for b in batch:
            x = b[k]; pad = T - len(x)
            xs.append(torch.cat([torch.zeros((pad,) + tuple(x.shape[1:]), dtype=x.dtype), x]) if pad else x)
        out[k] = torch.stack(xs)
    out["pad_mask"] = torch.stack([torch.cat([torch.ones(T - len(b["s"]), dtype=torch.bool),
                                               torch.zeros(len(b["s"]), dtype=torch.bool)]) for b in batch])
    return out


def save_histories(path, histories):
    with open(path, "wb") as fh:
        pickle.dump(histories, fh)


def load_histories(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)
