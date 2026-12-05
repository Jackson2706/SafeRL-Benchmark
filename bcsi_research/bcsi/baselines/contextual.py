"""Learned contextual baselines (B7 flat Transformer, B8 DeepSets, B9 ANP, B10 contrastive+conformal, B14 ensemble)
and internal controls (frozen context-free, context-free with replay updates, MLP aggregation).

All consume the SAME tensors as learned BCSI (history tokens, typed context tokens, masks, ego, action) and are
trained ONLY on executed-action outcomes. They predict risk directly (implicit composition); none receives the
consequence model, the alignment set or oracle quantities.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bcsi.models.belief import BeliefConfig, ContextBelief


class ContextRiskModel(nn.Module):
    """risk(h, K, u, a) = sigmoid(MLP([agg(h, K), u, a])). aggregator in {flat_transformer (B7), deepsets (B8),
    anp (B9), mlp (control), cross_attention (ablation: BCSI's encoder without composition)}."""

    def __init__(self, bcfg: BeliefConfig, u_dim: int, a_dim: int, rep_dim: int = 64, hidden: int = 128,
                 discrete_actions: int | None = None):
        super().__init__()
        cfg = BeliefConfig(**{**bcfg.__dict__, "M_s": rep_dim, "geom_dim": 0})
        self.enc = ContextBelief(cfg)
        self.discrete = discrete_actions
        a_in = discrete_actions or a_dim
        self.head = nn.Sequential(nn.Linear(rep_dim + u_dim + a_in, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, hist, hist_mask, ctx, ctx_type, ctx_mask, u, a, sample_latent=False):
        rep = self.enc(hist, hist_mask, ctx, ctx_type, ctx_mask, sample_latent).logits
        if self.discrete:
            a = F.one_hot(a.long(), self.discrete).float()
        return torch.sigmoid(self.head(torch.cat([rep, u, a], -1))).squeeze(-1)


def executed_nll(p, y, mask=None):
    p = p.clamp(1e-6, 1 - 1e-6); nll = -(y * p.log() + (1 - y) * (1 - p).log())
    return nll.mean() if mask is None else (nll * mask).sum() / mask.sum().clamp(min=1)


class ContextFreeRisk(nn.Module):
    """Controls: frozen context-free predictor (train in Phase I, freeze) and the same model with replay updates
    (Phase II updates on EXECUTED outcomes only - which, under bypass-only Phase II, never touch avoided actions)."""

    def __init__(self, x_dim: int, u_dim: int, a_dim: int, hidden=128, discrete_actions=None):
        super().__init__()
        self.discrete = discrete_actions
        self.net = nn.Sequential(nn.Linear(x_dim + u_dim + (discrete_actions or a_dim), hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x, u, a):
        if self.discrete:
            a = F.one_hot(a.long(), self.discrete).float()
        return torch.sigmoid(self.net(torch.cat([x, u, a], -1))).squeeze(-1)


class EnsembleCritic(nn.Module):
    """B14: deep ensemble safety critic (bootstrap members). Interval = member min/max (or mean +- k sd).
    Disagreement is NOT non-identification: the interval is labelled `approximate`."""

    def __init__(self, make_member, n_members: int = 5):
        super().__init__()
        self.members = nn.ModuleList([make_member() for _ in range(n_members)])

    def forward(self, *args, **kw):
        return torch.stack([m(*args, **kw) for m in self.members], 0)

    @torch.no_grad()
    def interval(self, *args, mode="minmax", k=2.0, **kw):
        p = self.forward(*args, **kw)
        if mode == "minmax":
            return p.mean(0), p.min(0).values, p.max(0).values
        m, s = p.mean(0), p.std(0)
        return m, (m - k * s).clamp(0, 1), (m + k * s).clamp(0, 1)


class ContrastiveAligner(nn.Module):
    """B10 stage 1: InfoNCE between local (primary) and anchored (contact) embeddings on bridge pairs."""

    def __init__(self, local_dim: int, anchor_dim: int, d: int = 32, temperature: float = 0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(local_dim, 64), nn.SiLU(), nn.Linear(64, d))
        self.g = nn.Sequential(nn.Linear(anchor_dim, 64), nn.SiLU(), nn.Linear(64, d))
        self.t = temperature

    def loss(self, x_local, x_anchor):
        zl = F.normalize(self.f(x_local), dim=-1); za = F.normalize(self.g(x_anchor), dim=-1)
        logits = zl @ za.T / self.t; tgt = torch.arange(len(zl), device=zl.device)
        return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))

    def soft_map(self, x_local, anchor_protos):
        """Soft correspondence of local inputs to anchored prototypes (rows sum to 1)."""
        return (F.normalize(self.f(x_local), dim=-1) @ F.normalize(self.g(anchor_protos), dim=-1).T / self.t).softmax(-1)


def split_conformal_band(p_cal, y_cal, alpha: float = 0.1):
    """B10 stage 2: split-conformal quantile of |y - p| on a calibration split of executed outcomes.
    Gives marginal coverage of the OUTCOME band [p - q, p + q]; NOT a coverage guarantee for the risk q*.
    Returned intervals are labelled `approximate`."""
    s = (y_cal - p_cal).abs()
    n = len(s); k = int(torch.ceil(torch.tensor((n + 1) * (1 - alpha))).item())
    if n == 0 or k > n:
        return 1.0                     # calibration set too small for level 1 - alpha: trivial band (C2)
    return float(torch.sort(s).values[k - 1])
