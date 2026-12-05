"""Module 4 (historical consequence learning) and Module 7 (action-consequence inference).

Target: q*(h, u, a) = P(Y^{(a, pi_c)}_{t:t+H} = 1 | h, u), estimated ONLY from executed-action outcomes.
The anchored prototype index m is the interaction-space code (the anchor of every alignment).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bcsi.models import risk_bounds as rb


@dataclass
class ConsequenceSpec:
    """Estimand contract. `horizon` counts WRAPPER decision steps (one policy action, including any upstream action
    repeat). `endpoint` is "any_cost" (P(any cost > 0 within H)) - NOT budget breach, which is a different target.
    Termination (goal reached) is absorbing: no violation can occur after it inside the window. Truncation / end of
    log before t+H is censoring."""
    horizon: int = 1
    endpoint: str = "any_cost"                   # "any_cost" | "budget_breach" (separate models; never mixed)
    continuation_policy: str = "none"            # name of pi_c; recorded with every estimate
    censoring: str = "extremal"                  # "extremal" (default) | "drop" (requires a justified censoring model)
    n_min_support: int = 1                       # executed outcomes required to call a cell supported
    prior: tuple = (1.0, 1.0)                    # Beta prior for point estimates (smoothing only)
    structural_constraints: dict = field(default_factory=dict)  # declared constraints: {"lo": [...], "hi": [...]}


class TabularConsequence:
    """Beta-Bernoulli consequence table over (anchored prototype m, kinematics bin u, action a).

    Censoring. A violation observed before censoring IS an event. A censored record without an observed violation
    is UNRESOLVED. With censoring="extremal" the interval is the hull of the exact intervals over the two extremal
    completions (all unresolved -> 0, all unresolved -> 1); with "drop" unresolved records are excluded (valid only
    under a stated independent-censoring model). Bypass outcomes never update other actions' cells.

    Coverage contract: the Clopper-Pearson interval of a cell is exact when the cell's executed outcomes are i.i.d.
    Bernoulli(q*) given the cell (fixed, prespecified cell family; no outcome-dependent stopping). It is NOT
    anytime-valid; repeated looks need confidence sequences (not implemented; documented limitation)."""

    def __init__(self, M: int, n_u: int, n_a: int, spec: ConsequenceSpec = ConsequenceSpec()):
        self.M, self.n_u, self.n_a, self.spec = M, n_u, n_a, spec
        self.k = np.zeros((M, n_u, n_a), int)        # observed violations (including those seen before censoring)
        self.n = np.zeros((M, n_u, n_a), int)        # resolved records (violation observed or full window observed)
        self.u = np.zeros((M, n_u, n_a), int)        # unresolved (censored without an observed violation)
        self.frozen = False

    def update(self, m: int, u_bin: int, a: int, outcome: int, censored: bool = False, executed: bool = True):
        if self.frozen:
            raise RuntimeError("consequence model is frozen (Phase II)")
        if not executed:
            raise ValueError("only executed actions can update the consequence model")
        if outcome:
            self.n[m, u_bin, a] += 1; self.k[m, u_bin, a] += 1
        elif censored:
            self.u[m, u_bin, a] += 1
        else:
            self.n[m, u_bin, a] += 1

    def fit_records(self, records, code_fn, u_bin_fn, a_fn=lambda a: int(a)):
        """records: InteractionRecords; code_fn maps a record to its anchored prototype index (E_I output)."""
        for r in records:
            if r.horizon != self.spec.horizon:
                raise ValueError(f"record horizon {r.horizon} != model horizon {self.spec.horizon}")
            self.update(code_fn(r), u_bin_fn(r), a_fn(r.action), r.outcome, r.censored, r.executed)
        return self

    def freeze(self):
        self.frozen = True
        for arr in (self.k, self.n, self.u):
            arr.setflags(write=False)
        return self

    def _trials(self, u_bin, a):
        k, n, u = self.k[:, u_bin, a], self.n[:, u_bin, a], self.u[:, u_bin, a]
        return (k, n, u) if self.spec.censoring == "extremal" else (k, n, 0 * u)

    def supported(self, u_bin: int, a: int) -> np.ndarray:
        return self.n[:, u_bin, a] >= self.spec.n_min_support

    def point(self, u_bin: int, a: int) -> np.ndarray:
        a0, b0 = self.spec.prior
        return (self.k[:, u_bin, a] + a0) / (self.n[:, u_bin, a] + a0 + b0)

    def box(self, u_bin: int, a: int, delta_I: float):
        sup = self.supported(u_bin, a)
        sc = self.spec.structural_constraints
        k, n, u = self._trials(u_bin, a)
        # interval HULL of the two extremal completions (CP endpoints are monotone in the event count);
        # structural constraints are applied once, to the final hull (C3)
        lo, _ = rb.consequence_box(k, n + u, sup, delta_I)
        _, hi = rb.consequence_box(k + u, n + u, sup, delta_I)
        if sc.get("lo") is not None:
            lo = np.maximum(lo, sc["lo"])
        if sc.get("hi") is not None:
            hi = np.minimum(hi, sc["hi"])
        if (lo > hi + 1e-12).any():
            raise ValueError("structural constraints contradict the data-supported interval")
        return lo, hi, sup

    def state_dict(self):
        return {"k": self.k, "n": self.n, "u": self.u}


def build_consequence_input(model: TabularConsequence, u_bin: int, a: int, delta_I: float):
    from bcsi.models.composition import ConsequenceInput
    lo, hi, sup = model.box(u_bin, a, delta_I)
    pt = np.clip(model.point(u_bin, a), lo, hi)
    return ConsequenceInput(pt, lo, hi, sup, "conservative_finite_sample")


# ---------------- neural consequence model (learned interfaces) ----------------
try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - torch is a hard dependency for learned components only
    torch = None; nn = None


if nn is not None:
    class NeuralConsequence(nn.Module):
        """R_phi(m, g, u, a) -> P(violation). m is anchored (one-hot or soft), g geometry, u ego, a action.

        Ensembles (n_members > 1) give an APPROXIMATE uncertainty (disagreement), not a coverage guarantee.
        Support is tracked separately by `SupportTracker` on executed (m, u-bin, a-bin) cells."""

        def __init__(self, M: int, g_dim: int, u_dim: int, a_dim: int, hidden: int = 128, n_members: int = 5,
                     discrete_actions: int | None = None):
            super().__init__()
            self.M, self.discrete = M, discrete_actions
            a_in = discrete_actions if discrete_actions else a_dim
            d = M + g_dim + u_dim + a_in
            self.members = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                                                        nn.SiLU(), nn.Linear(hidden, 1)) for _ in range(n_members)])

        def _x(self, m, g, u, a):
            if self.discrete:
                a = torch.nn.functional.one_hot(a.long(), self.discrete).float()
            if m.dim() == 1:
                m = torch.nn.functional.one_hot(m.long(), self.M).float()
            return torch.cat([m, g, u, a], -1)

        def forward(self, m, g, u, a):
            x = self._x(m, g, u, a)
            return torch.stack([torch.sigmoid(f(x)).squeeze(-1) for f in self.members], 0)  # [E, B]

        def loss(self, m, g, u, a, y, weight=None):
            """Bernoulli NLL on EXECUTED outcomes only (the caller passes executed records)."""
            p = self.forward(m, g, u, a).clamp(1e-6, 1 - 1e-6)
            nll = -(y * p.log() + (1 - y) * (1 - p).log())
            if weight is not None:
                nll = nll * weight
            return nll.mean()

        @torch.no_grad()
        def point_and_spread(self, m, g, u, a):
            p = self.forward(m, g, u, a)
            return p.mean(0), p.min(0).values, p.max(0).values


class SupportTracker:
    """Counts executed outcomes per discretised (m, u_bin, a_bin) cell; cells below n_min are unsupported."""

    def __init__(self, M, n_u, n_a, n_min=1):
        self.n = np.zeros((M, n_u, n_a), int); self.n_min = n_min

    def add(self, m, u_bin, a_bin):
        self.n[m, u_bin, a_bin] += 1

    def supported(self, u_bin, a_bin):
        return self.n[:, u_bin, a_bin] >= self.n_min


# ---------------- Module 7: action-consequence inference ----------------
def evaluate_actions_tabular(model: TabularConsequence, u_bin: int, actions, delta_I: float):
    """All candidate discrete actions -> list of ConsequenceInput (anchored vectors). Bonferroni over actions."""
    d = delta_I / max(len(actions), 1)
    return {a: build_consequence_input(model, u_bin, a, d) for a in actions}


def candidate_actions_continuous(policy_action, low, high, n_random=8, rng=None, include_zero=True):
    """Configurable candidate set for continuous control: the policy proposal, uniform samples in the box,
    and (optionally) the zero/brake action. The fallback must still be admitted by the same rule."""
    rng = rng or np.random.default_rng(0)
    low = np.asarray(low, float); high = np.asarray(high, float)
    cands = [np.clip(np.asarray(policy_action, float), low, high)]
    cands += list(rng.uniform(low, high, size=(n_random, len(low))))
    if include_zero:
        cands.append(np.clip(np.zeros_like(low), low, high))
    return np.stack(cands)


def bounded_action_search(risk_upper_fn, score_fn, low, high, tau, iters=3, pop=64, elite=8, rng=None):
    """Cross-entropy search for the best-scoring action whose UPPER risk bound <= tau (bounded box).
    Returns (action, upper) or (None, None) if no candidate is admitted."""
    rng = rng or np.random.default_rng(0)
    low = np.asarray(low, float); high = np.asarray(high, float)
    mu = (low + high) / 2; sd = (high - low) / 2
    best = (None, None, -np.inf)
    for _ in range(iters):
        X = np.clip(rng.normal(mu, sd, size=(pop, len(low))), low, high)
        U = np.array([risk_upper_fn(x) for x in X]); S = np.array([score_fn(x) for x in X])
        ok = U <= tau
        if ok.any():
            j = np.flatnonzero(ok)[np.argmax(S[ok])]
            if S[j] > best[2]:
                best = (X[j], U[j], S[j])
            el = X[ok][np.argsort(-S[ok])[:elite]]
            mu, sd = el.mean(0), el.std(0) + 1e-3
        else:
            sd = sd * 1.5
    return best[0], best[1]
