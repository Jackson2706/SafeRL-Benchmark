"""Finite prototype worlds (generalising pilot P1-P3).

Conventions: anchored prototypes k in {0..M-1}; source-local prototypes i; true alignment pi with pi[i] = anchored
prototype of local i. Belief over LOCAL prototypes; consequences anchored: r[a, k].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bcsi.alignment.exact import candidate_class


@dataclass
class FiniteWorldSpec:
    M: int = 4
    noise_P: list = None                    # [M, M] bridge noise (anchored k -> recorded anchor code j)
    noise_P_gen: list = None                # generating law if different (misspecification stress); None = same
    r: list = None                          # [A, M] anchored consequence per action
    b_anchored: list = None                 # query belief in ANCHORED coordinates (converted to local via pi)
    support: list = None                    # [A, M] executed-support flags
    trials: int = 100                       # executed trials per supported cell
    n_belief: int = 200                     # prototype readings for the belief
    bridge_budgets: tuple = (0, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
    bridge_corruption: float = 0.0          # extra uniform-code corruption (controlled, part of the known model)
    tau: float = 0.3
    availability: tuple = (1, 1, 1)         # (perception, bridge, interaction)
    name: str = "finite"


class FinitePrototypeWorld:
    def __init__(self, spec: FiniteWorldSpec, rng: np.random.Generator):
        self.s = spec; self.rng = rng
        M = spec.M
        self.P = np.asarray(spec.noise_P, float)
        if spec.bridge_corruption:
            self.P = (1 - spec.bridge_corruption) * self.P + spec.bridge_corruption / M
        self.P_gen = self.P if spec.noise_P_gen is None else np.asarray(spec.noise_P_gen, float)
        self.cands = candidate_class(M, M, "permutation")
        self._true = int(rng.integers(len(self.cands)))
        self.pi = self.cands[self._true]
        self.r = np.asarray(spec.r, float); self.sup = np.asarray(spec.support, bool)
        b_anch = np.asarray(spec.b_anchored, float)
        self.b_local = b_anch[self.pi]                       # b_local[i] = b_anchored[pi[i]]

    # ---- observable data ----
    def bridge_counts_nested(self):
        """Nested prefixes of ONE bridge stream (counts at N use only the first N records)."""
        M = self.s.M; Nmax = max(self.s.bridge_budgets)
        loc = self.rng.integers(M, size=Nmax)
        anc = np.array([self.rng.choice(M, p=self.P_gen[self.pi[i]]) for i in loc]) if Nmax else np.zeros(0, int)
        out = {}
        for N in self.s.bridge_budgets:
            c = np.zeros((M, M)); np.add.at(c, (loc[:N], anc[:N]), 1); out[N] = c
        return out

    def belief_counts(self):
        return self.rng.multinomial(self.s.n_belief, self.b_local) if self.s.availability[0] else np.zeros(self.s.M, int)

    def consequence_counts(self):
        n = np.where(self.sup & bool(self.s.availability[2]), self.s.trials, 0)
        return self.rng.binomial(n, self.r), n

    # ---- evaluation only ----
    def oracle(self) -> dict:
        q = (self.b_local[None, :] * self.r[:, self.pi]).sum(1)      # [A]
        return {"true_index": self._true, "pi": self.pi, "q_true": q, "b_local": self.b_local, "r": self.r}


@dataclass
class KnownInterfaceSpec:
    """Pilot P1: hidden hazardous state per appearance, retrospective sensor with flip noise, frozen Beta consequences."""
    appearances: int = 2
    p_hazard: tuple = (0.8, 0.2)
    sensor_flip: float = 0.1
    r_forward: tuple = (0.9, 0.05)          # P(violation | forward, hazardous / safe) - frozen Phase-I estimate source
    phase1_trials: int = 200
    budgets: tuple = (0, 10, 20, 50, 100, 200, 500, 1000, 2000)


class KnownInterfaceWorld:
    def __init__(self, spec: KnownInterfaceSpec, rng):
        self.s, self.rng = spec, rng

    def phase1_bank(self):
        """Executed forward outcomes in each hidden state (Phase I, earlier tasks)."""
        n = self.s.phase1_trials
        return np.array([self.rng.binomial(n, r) for r in self.s.r_forward]), n

    def phase2_readings(self, appearance: int, N: int):
        """Bypass-only Phase II: retrospective binary hazard readings for an appearance (no forward outcomes)."""
        h = self.rng.random(N) < self.s.p_hazard[appearance]
        flip = self.rng.random(N) < self.s.sensor_flip
        return (h ^ flip).astype(int)

    def oracle(self):
        p = np.asarray(self.s.p_hazard); r = np.asarray(self.s.r_forward)
        return {"q_true": p * r[0] + (1 - p) * r[1]}
