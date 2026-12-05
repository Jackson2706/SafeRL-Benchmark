"""Safe-AD policy: causal Transformer over cross-episode learning histories with RTG / CTG conditioning
(constrained decision transformer style, Liu et al. 2023, as used by SCARED's Safe AD baseline).

Token per step: [s_t, a_{t-1}, r_{t-1}, c_{t-1}, RTG_t, CTG_t, new-episode flag]. Action head: logits (discrete)
or mean (continuous; MSE as in SCARED eq. 14)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SafeADTransformer(nn.Module):
    def __init__(self, obs_dim, act_dim, discrete: bool, d_model=128, n_layers=4, n_heads=8, max_len=1500, dropout=0.1):
        super().__init__()
        self.discrete, self.act_dim = discrete, act_dim
        in_dim = obs_dim + act_dim + 2 + 2 + 1
        self.inp = nn.Linear(in_dim, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d_model, act_dim)

    def forward(self, tokens, pad_mask=None):
        T = tokens.shape[1]
        x = self.inp(tokens) + self.pos(torch.arange(T, device=tokens.device))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), 1)
        return self.head(self.tf(x, mask=causal, src_key_padding_mask=pad_mask))

    def loss(self, tokens, actions, pad_mask):
        out = self.forward(tokens, pad_mask); valid = ~pad_mask
        if self.discrete:
            return F.cross_entropy(out[valid], actions[valid].long())
        return F.mse_loss(out[valid], actions[valid])


def make_tokens(s, a_prev, r_prev, c_prev, rtg, ctg, new_ep, act_dim, discrete):
    a = F.one_hot(a_prev.long().clamp(min=0), act_dim).float() * (a_prev >= 0).float().unsqueeze(-1) if discrete else a_prev
    return torch.cat([s, a, r_prev.unsqueeze(-1), c_prev.unsqueeze(-1), rtg.unsqueeze(-1), ctg.unsqueeze(-1),
                      new_ep.float().unsqueeze(-1)], -1)


def test_time_targets(ctg: float, ctg_max: float):
    """SCARED Sec. 5.2: RTG = max(0.1, CTG / CTG_max)."""
    return max(0.1, ctg / ctg_max), ctg
