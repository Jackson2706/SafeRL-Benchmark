"""Configurable training objectives for Module 2. Proper probabilistic losses only.

Asymmetric by design: a low-information view is trained to PREDICT a high-information view's code distribution
(cross-entropy to a stop-gradient target), never to MATCH it symmetrically, so views with unequal information
content are not forced to identical posteriors.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reconstruction_nll(decoder_mu, decoder_logvar, target, mask=None):
    nll = 0.5 * (((target - decoder_mu) ** 2) / decoder_logvar.exp() + decoder_logvar).sum(-1)
    return _masked_mean(nll, mask)


def retrospective_prediction(primary_logits, secondary_probs, mask):
    """Predict the (later-revealed) retrospective code distribution from the primary view. Target is detached."""
    ce = -(secondary_probs.detach() * F.log_softmax(primary_logits, -1)).sum(-1)
    return _masked_mean(ce, mask)


def temporal_prediction(pred_mu, pred_logvar, next_obs, mask=None):
    return reconstruction_nll(pred_mu, pred_logvar, next_obs, mask)


def action_outcome_nll(p_violation, outcome, executed_mask):
    """Bernoulli NLL on EXECUTED actions only (shapes the interaction / anchor space)."""
    p = p_violation.clamp(1e-6, 1 - 1e-6)
    nll = -(outcome * p.log() + (1 - outcome) * (1 - p).log())
    return _masked_mean(nll, executed_mask)


def bridge_alignment_nll(local_probs, anchor_code, align_matrix, noise_P, mask=None):
    """-log sum_k (local_probs @ C)[k] P[k, anchor_code]: observable bridge records under the CURRENT alignment C.
    Optional; when enabled the encoder sees bridge data, so the alignment set must be computed on held-out bridges."""
    pk = local_probs @ align_matrix                                     # [B, M]
    lik = (pk * noise_P[:, anchor_code].T).sum(-1).clamp_min(1e-12)
    return _masked_mean(-lik.log(), mask)


def iic_with_marginal_entropy(p1, p2, lam: float = 1.5):
    """IIC mutual information between paired views, with an extra marginal-entropy weight (pilot P4: lam = 1.5
    prevented collapse). Returns the LOSS (negative objective)."""
    P = (p1.unsqueeze(2) * p2.unsqueeze(1)).mean(0); P = ((P + P.T) / 2).clamp_min(1e-12)
    pi, pj = P.sum(1, keepdim=True), P.sum(0, keepdim=True)
    mi = (P * (P.log() - pi.log() - pj.log())).sum()
    h_marg = -(pi * pi.log()).sum()
    return -(mi + (lam - 1.0) * h_marg)


def safety_shaping(proto_probs, outcome, executed_mask, head):
    """Optional safety-functional shaping: outcome predicted from the code (executed actions only). Off by default."""
    return action_outcome_nll(torch.sigmoid(head(proto_probs)).squeeze(-1), outcome, executed_mask)


def collapse_diagnostics(proto_probs, mask=None) -> dict:
    """Usage entropy and dead-prototype count. A diagnostic, not a guarantee."""
    p = proto_probs if mask is None else proto_probs[mask]
    marg = p.mean(0)
    H = float(-(marg * marg.clamp_min(1e-12).log()).sum())
    return {"marginal_entropy": H, "max_entropy": float(torch.log(torch.tensor(float(p.shape[-1])))),
            "dead_prototypes": int((marg < 1e-3).sum()), "mean_confidence": float(p.max(-1).values.mean())}


def _masked_mean(x, mask):
    if mask is None:
        return x.mean()
    m = mask.float()
    return (x * m).sum() / m.sum().clamp(min=1.0)
