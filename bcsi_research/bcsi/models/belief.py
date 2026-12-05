"""Module 6 - Context-Conditioned Belief Inference.

    e_t = E_local(h_t)                 (causal history; GRU or causal Transformer)
    M   = E_context(K_P, K_E)          (typed, unordered tokens: NO positional encoding)
    z_t = Decoder(e_t, M)              (cross-attention: query = e_t, keys/values = M)
    b_t = softmax(W z_t)  in Delta^{M_s - 1};  optional geometry head (mu, logvar) for hybrid conditions.

Alternative aggregators with the same interface: mlp (flattened padded context, order-dependent control),
deepsets, flat_transformer (one sequence over history + context), anp (attentive neural process).
All modules accept explicit padding masks (True = valid token).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BeliefConfig:
    hist_dim: int
    ctx_dim: int
    n_ctx_types: int = 3          # perception, dynamics, bridge
    M_s: int = 4                  # source-local prototypes
    geom_dim: int = 0             # 0 -> categorical only
    d_model: int = 64
    n_heads: int = 4
    ctx_layers: int = 2
    dec_layers: int = 1
    ff_dim: int = 128
    dropout: float = 0.0
    local_encoder: str = "gru"    # "gru" | "causal_transformer"
    aggregator: str = "cross_attention"   # | mlp | deepsets | flat_transformer | anp
    max_ctx: int = 256            # capacity (used by the mlp aggregator and banks)
    max_hist: int = 128


@dataclass
class BeliefOutput:
    logits: torch.Tensor          # [B, M_s]
    geom_mu: torch.Tensor | None = None
    geom_logvar: torch.Tensor | None = None
    kl: torch.Tensor | None = None  # ANP latent KL (training only)

    @property
    def probs(self):
        return self.logits.softmax(-1)


class LocalEncoder(nn.Module):
    def __init__(self, c: BeliefConfig):
        super().__init__()
        self.kind = c.local_encoder
        self.inp = nn.Linear(c.hist_dim, c.d_model)
        if self.kind == "gru":
            self.rnn = nn.GRU(c.d_model, c.d_model, batch_first=True)
        else:
            self.pos = nn.Parameter(torch.zeros(1, c.max_hist, c.d_model))  # history IS ordered
            layer = nn.TransformerEncoderLayer(c.d_model, c.n_heads, c.ff_dim, c.dropout, batch_first=True)
            self.tf = nn.TransformerEncoder(layer, 1)

    def forward(self, h, h_mask):
        """h [B, T, hist_dim], h_mask [B, T] (True valid, left-aligned). Returns e_t at the LAST valid step."""
        x = self.inp(h)
        last = h_mask.long().sum(1).clamp(min=1) - 1
        if self.kind == "gru":
            out, _ = self.rnn(x)
        else:
            T = x.shape[1]
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            out = self.tf(x + self.pos[:, :T], mask=causal, src_key_padding_mask=~h_mask)
        return out[torch.arange(x.shape[0]), last]


class ContextEncoder(nn.Module):
    """Unordered typed tokens: value projection + source-type embedding + availability/reliability features."""

    def __init__(self, c: BeliefConfig):
        super().__init__()
        self.inp = nn.Linear(c.ctx_dim, c.d_model)
        self.type_emb = nn.Embedding(c.n_ctx_types, c.d_model)
        layer = nn.TransformerEncoderLayer(c.d_model, c.n_heads, c.ff_dim, c.dropout, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, c.ctx_layers) if c.ctx_layers > 0 else None

    def forward(self, ctx, ctx_type, ctx_mask):
        x = self.inp(ctx) + self.type_emb(ctx_type)
        if self.tf is not None:
            safe = ctx_mask.clone(); safe[~safe.any(1), 0] = True           # avoid all-masked rows (NaN)
            x = self.tf(x, src_key_padding_mask=~safe)
        return x * ctx_mask.unsqueeze(-1)


class Heads(nn.Module):
    def __init__(self, c: BeliefConfig, d_in: int):
        super().__init__()
        self.proto = nn.Linear(d_in, c.M_s)
        self.geom = nn.Linear(d_in, 2 * c.geom_dim) if c.geom_dim else None

    def forward(self, z, kl=None):
        mu = lv = None
        if self.geom is not None:
            mu, lv = self.geom(z).chunk(2, -1); lv = lv.clamp(-8, 5)
        return BeliefOutput(self.proto(z), mu, lv, kl)


def _masked_mean(x, m):
    w = m.float().unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp(min=1.0)


class ContextBelief(nn.Module):
    """BCSI default (cross-attention) and the alternative aggregators, selected by cfg.aggregator."""

    def __init__(self, c: BeliefConfig):
        super().__init__()
        self.c = c
        self.local = LocalEncoder(c)
        agg = c.aggregator
        if agg in ("cross_attention", "anp"):
            self.ctx = ContextEncoder(c)
            self.dec = nn.ModuleList([nn.MultiheadAttention(c.d_model, c.n_heads, c.dropout, batch_first=True)
                                      for _ in range(c.dec_layers)])
            self.dec_ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(c.d_model), nn.Linear(c.d_model, c.ff_dim), nn.SiLU(),
                                                       nn.Linear(c.ff_dim, c.d_model)) for _ in range(c.dec_layers)])
            d_out = c.d_model
            if agg == "anp":
                self.lat = nn.Linear(c.d_model, 2 * c.d_model); d_out = 2 * c.d_model
        elif agg == "deepsets":
            self.ctx_in = nn.Linear(c.ctx_dim, c.d_model); self.type_emb = nn.Embedding(c.n_ctx_types, c.d_model)
            self.phi = nn.Sequential(nn.SiLU(), nn.Linear(c.d_model, c.d_model), nn.SiLU(), nn.Linear(c.d_model, c.d_model))
            self.rho = nn.Sequential(nn.Linear(2 * c.d_model, c.ff_dim), nn.SiLU(), nn.Linear(c.ff_dim, c.d_model))
            d_out = c.d_model
        elif agg == "mlp":
            self.ctx_in = nn.Linear(c.ctx_dim + c.n_ctx_types + 1, 8)
            self.mlp = nn.Sequential(nn.Linear(c.max_ctx * 8 + c.d_model, c.ff_dim), nn.SiLU(), nn.Linear(c.ff_dim, c.d_model))
            d_out = c.d_model
        elif agg == "flat_transformer":
            self.ctx_in = nn.Linear(c.ctx_dim, c.d_model); self.type_emb = nn.Embedding(c.n_ctx_types + 1, c.d_model)
            self.cls = nn.Parameter(torch.zeros(1, 1, c.d_model))
            layer = nn.TransformerEncoderLayer(c.d_model, c.n_heads, c.ff_dim, c.dropout, batch_first=True)
            self.tf = nn.TransformerEncoder(layer, c.ctx_layers + c.dec_layers)
            d_out = c.d_model
        else:
            raise ValueError(f"unknown aggregator {agg}")
        self.heads = Heads(c, d_out)

    def forward(self, hist, hist_mask, ctx, ctx_type, ctx_mask, sample_latent: bool = False) -> BeliefOutput:
        e = self.local(hist, hist_mask)                                    # [B, d]
        agg = self.c.aggregator
        if agg in ("cross_attention", "anp"):
            Mtok = self.ctx(ctx, ctx_type, ctx_mask)
            empty = ~ctx_mask.any(1)
            km = ~ctx_mask.clone(); km[empty, 0] = False                   # attend to a zero token if empty
            q = e.unsqueeze(1)
            for att, ff in zip(self.dec, self.dec_ff):
                a, _ = att(q, Mtok, Mtok, key_padding_mask=km)
                q = q + a; q = q + ff(q)
            z = q.squeeze(1); kl = None
            if agg == "anp":
                mu, lv = self.lat(_masked_mean(Mtok, ctx_mask)).chunk(2, -1); lv = lv.clamp(-8, 5)
                s = mu + (torch.randn_like(mu) * (0.5 * lv).exp() if sample_latent else 0)
                kl = 0.5 * (mu.pow(2) + lv.exp() - 1 - lv).sum(-1).mean()
                z = torch.cat([z, s], -1)
            return self.heads(z, kl)
        if agg == "deepsets":
            x = self.phi(self.ctx_in(ctx) + self.type_emb(ctx_type))
            return self.heads(self.rho(torch.cat([e, _masked_mean(x, ctx_mask)], -1)))
        if agg == "mlp":
            B, N, _ = ctx.shape
            if N > self.c.max_ctx:
                raise ValueError("context exceeds mlp aggregator capacity")
            feat = torch.cat([ctx, F.one_hot(ctx_type, self.c.n_ctx_types).float(), ctx_mask.float().unsqueeze(-1)], -1)
            x = self.ctx_in(feat) * ctx_mask.unsqueeze(-1)
            x = F.pad(x, (0, 0, 0, self.c.max_ctx - N)).reshape(B, -1)
            return self.heads(self.mlp(torch.cat([x, e], -1)))
        # flat transformer: [CLS, e_t, ctx...]
        B = ctx.shape[0]
        toks = torch.cat([self.cls.expand(B, -1, -1), e.unsqueeze(1),
                          self.ctx_in(ctx) + self.type_emb(ctx_type)], 1)
        mask = torch.cat([torch.ones(B, 2, dtype=torch.bool, device=ctx.device), ctx_mask], 1)
        out = self.tf(toks, src_key_padding_mask=~mask)
        return self.heads(out[:, 0])


def belief_loss(out: BeliefOutput, target_code=None, target_mask=None, geom_target=None, geom_mask=None, kl_weight=1e-3):
    """Proper scoring rules only: categorical NLL on available retrospective codes (masked), Gaussian NLL on
    available geometry, plus the ANP KL. Unavailable targets contribute nothing (no imputation)."""
    loss = out.logits.new_zeros(())
    if target_code is not None:
        m = target_mask.float() if target_mask is not None else torch.ones_like(target_code, dtype=torch.float)
        ce = F.cross_entropy(out.logits, target_code.clamp(min=0), reduction="none")
        loss = loss + (ce * m).sum() / m.sum().clamp(min=1)
    if geom_target is not None and out.geom_mu is not None:
        m = geom_mask.float() if geom_mask is not None else torch.ones(geom_target.shape[0], device=geom_target.device)
        nll = 0.5 * (((geom_target - out.geom_mu) ** 2) / out.geom_logvar.exp() + out.geom_logvar).sum(-1)
        loss = loss + (nll * m).sum() / m.sum().clamp(min=1)
    if out.kl is not None:
        loss = loss + kl_weight * out.kl
    return loss


def belief_box_from_ensemble(prob_members: torch.Tensor, widen: float = 0.0):
    """APPROXIMATE belief box from an ensemble [E, B, M_s]: per-cell min / max (+widen), clipped to [0, 1].
    No finite-sample guarantee: downstream intervals inherit calibration='approximate'."""
    lo = (prob_members.min(0).values - widen).clamp(0, 1)
    hi = (prob_members.max(0).values + widen).clamp(0, 1)
    return lo, hi
