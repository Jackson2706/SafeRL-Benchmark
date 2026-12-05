"""Adapters that put the Module-9 filter on top of a contextual RL policy (AMAGO-based SCARED / Q-Barrier agents).

The base policy proposes; BCSI scores candidates; the filter chooses. No gradient flows from the filter into the
policy and no policy-performance claim is implied by this code. Integration with AMAGO happens in a separate
process/venv (see docs/RUN_GUIDE.md) through `PolicyProposer`, so BCSI does not import AMAGO.
"""
from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from bcsi.policy.safety_filter import FilterConfig, decide


class PolicyProposer(Protocol):
    def propose(self, obs) -> dict:          # action -> preference score (logit / log-prob / Q)
        ...


class RiskScorer(Protocol):
    def score(self, obs, actions) -> list:   # list[RiskEstimate]
        ...


class FilteredPolicy:
    def __init__(self, proposer: PolicyProposer, scorer: RiskScorer, cfg: FilterConfig, log: Callable | None = None):
        self.proposer, self.scorer, self.cfg, self.log = proposer, scorer, cfg, log

    def act(self, obs):
        prefs = self.proposer.propose(obs)
        ests = self.scorer.score(obs, list(prefs.keys()))
        d = decide(ests, prefs, self.cfg)
        if self.log:
            self.log({"filter_status": d.status, "n_admitted": sum(s == "admitted" for s in d.per_action.values()),
                      "inspection": d.inspection_requested})
        return d


class DiscreteTopKProposer:
    """Wrap a callable returning action logits (e.g. an exported AMAGO policy head) into a proposer."""

    def __init__(self, logits_fn: Callable, k: int | None = None):
        self.logits_fn, self.k = logits_fn, k

    def propose(self, obs):
        lg = np.asarray(self.logits_fn(obs), float)
        idx = np.argsort(-lg)[: self.k] if self.k else np.arange(len(lg))
        return {int(i): float(lg[i]) for i in idx}


class ContinuousSampleProposer:
    """Policy mean + samples + configurable extra candidates (zero/brake). Scores = policy log-density."""

    def __init__(self, sample_fn: Callable, n: int = 8, extra=()):
        self.sample_fn, self.n, self.extra = sample_fn, n, extra

    def propose(self, obs):
        acts, logp = self.sample_fn(obs, self.n)          # [n, d], [n]
        out = {tuple(np.round(a, 8)): float(l) for a, l in zip(acts, logp)}
        for e in self.extra:
            out.setdefault(tuple(np.round(np.asarray(e, float), 8)), -np.inf)
        return out
