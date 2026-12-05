"""Source-local encoders E_P, E_E, E_I.

Each encoder maps its source's input to a LocalCode:
  proto_probs  [B, M_s]   distribution over FIXED-COUNT categorical prototypes (coordinates are parameters that
                          are frozen together with the encoder in Phase II)
  geom_mu / geom_logvar   partially observed continuous geometry (optional)
  ego                     observable ego-kinematics passed through unchanged (never inferred)
  mask                    availability of the source reading
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class EncoderConfig:
    in_dim: int
    M_s: int = 4
    geom_dim: int = 0
    backbone: str = "mlp"          # mlp | gru | cnn
    hidden: int = 128
    proto_dim: int = 32
    temperature: float = 1.0
    image_shape: tuple = ()        # (C, H, W) for cnn


@dataclass
class LocalCode:
    proto_probs: torch.Tensor
    proto_logits: torch.Tensor
    embedding: torch.Tensor
    geom_mu: torch.Tensor | None
    geom_logvar: torch.Tensor | None
    ego: torch.Tensor | None
    mask: torch.Tensor


def _backbone(c: EncoderConfig) -> nn.Module:
    if c.backbone == "mlp":
        return nn.Sequential(nn.Linear(c.in_dim, c.hidden), nn.SiLU(), nn.Linear(c.hidden, c.hidden), nn.SiLU())
    if c.backbone == "gru":
        class G(nn.Module):
            def __init__(s):
                super().__init__(); s.inp = nn.Linear(c.in_dim, c.hidden); s.rnn = nn.GRU(c.hidden, c.hidden, batch_first=True)
            def forward(s, x, mask=None):                    # x [B, T, in_dim], left-aligned, mask [B, T]
                out, _ = s.rnn(s.inp(x))
                last = (mask.long().sum(1).clamp(min=1) - 1) if mask is not None else torch.full((x.shape[0],), x.shape[1] - 1, device=x.device)
                return out[torch.arange(x.shape[0]), last]
        return G()
    if c.backbone == "cnn":
        C, H, W = c.image_shape
        return nn.Sequential(nn.Conv2d(C, 16, 3, 2, 1), nn.SiLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
                             nn.Flatten(), nn.LazyLinear(c.hidden), nn.SiLU())
    raise ValueError(c.backbone)


class SourceEncoder(nn.Module):
    def __init__(self, c: EncoderConfig):
        super().__init__()
        self.c = c
        self.body = _backbone(c)
        self.to_proto_space = nn.Linear(c.hidden, c.proto_dim)
        self.prototypes = nn.Parameter(torch.randn(c.M_s, c.proto_dim) / c.proto_dim ** 0.5)  # frozen in Phase II
        self.geom = nn.Linear(c.hidden, 2 * c.geom_dim) if c.geom_dim else None

    def forward(self, x, mask=None, ego=None, seq_mask=None) -> LocalCode:
        h = self.body(x, seq_mask) if self.c.backbone == "gru" else self.body(x)
        z = self.to_proto_space(h)
        logits = -torch.cdist(z, self.prototypes).pow(2) / self.c.temperature
        mu = lv = None
        if self.geom is not None:
            mu, lv = self.geom(h).chunk(2, -1); lv = lv.clamp(-8, 5)
        m = mask if mask is not None else torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        return LocalCode(logits.softmax(-1), logits, z, mu, lv, ego, m)


def make_encoders(cfg: dict) -> nn.ModuleDict:
    """cfg: {"P": EncoderConfig kwargs, "E": ..., "I": ...}; any source may be omitted (ablations A7/A8)."""
    return nn.ModuleDict({s: SourceEncoder(EncoderConfig(**kw)) for s, kw in cfg.items()})
