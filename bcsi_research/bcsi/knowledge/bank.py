"""Knowledge bank with four collections K_P, K_E, K_I, K_B, separate from ordinary RL replay.

* append-only by default; optional bounded storage with reservoir sampling (seeded, per collection)
* every inserted record receives a global monotone `release_index` (used by the availability rule)
* read-only snapshots and stable hashes; `phase2_update` refuses K_I records
* `query()` applies bcsi.utils.fairness.record_usable, so context builders cannot see unreleased or out-of-scope data

Memory size is not knowledge: `summary()` reports effective (distinct-source) counts next to raw sizes.
"""
from __future__ import annotations

import copy
import dataclasses
import pickle
from collections import Counter

import numpy as np

from bcsi.records import BridgeRecord, DynamicsRecord, InteractionRecord, PerceptionRecord
from bcsi.utils.fairness import Query, record_usable
from bcsi.utils.hashing import stable_hash

COLLECTIONS = {"K_P": PerceptionRecord, "K_E": DynamicsRecord, "K_I": InteractionRecord, "K_B": BridgeRecord}
PHASE2_WRITABLE = ("K_P", "K_E", "K_B")
VERSION = 1


class BankFrozenError(RuntimeError):
    pass


class KnowledgeBank:
    def __init__(self, capacity: dict | None = None, seed: int = 0):
        self.K = {k: [] for k in COLLECTIONS}
        self.capacity = {k: (capacity or {}).get(k) for k in COLLECTIONS}      # None = unbounded
        self.seen = Counter()                                                  # records offered (reservoir)
        self.rng = np.random.default_rng(seed)
        self.release_cursor = 0
        self.frozen = set()
        self.version = VERSION

    # ---- writing ----
    def _insert(self, name: str, rec):
        if name in self.frozen:
            raise BankFrozenError(f"{name} is frozen")
        if not isinstance(rec, COLLECTIONS[name]):
            raise TypeError(f"{name} accepts {COLLECTIONS[name].__name__}, got {type(rec).__name__}")
        rec = dataclasses.replace(rec, prov=dataclasses.replace(rec.prov, release_index=self.release_cursor))
        self.release_cursor += 1
        self.seen[name] += 1
        cap = self.capacity[name]
        if cap is None or len(self.K[name]) < cap:
            self.K[name].append(rec)
        else:                                                                  # reservoir sampling (Algorithm R)
            j = int(self.rng.integers(self.seen[name]))
            if j < cap:
                self.K[name][j] = rec
        return rec

    def add(self, name: str, records):
        return [self._insert(name, r) for r in records]

    def add_evidence(self, evidence: dict):
        """evidence = output of bcsi.evidence.extraction.extract(): {"D_P": [...], "D_E": [...], "D_I": [...], "D_B": [...]}"""
        m = {"D_P": "K_P", "D_E": "K_E", "D_I": "K_I", "D_B": "K_B"}
        for d, k in m.items():
            self.add(k, evidence.get(d, []))

    def freeze(self, *names):
        self.frozen.update(names or COLLECTIONS)

    def phase2_update(self, evidence: dict):
        """Controlled Phase II: K_P, K_E, K_B may grow; K_I must be frozen and receive nothing."""
        if "K_I" not in self.frozen:
            raise BankFrozenError("freeze K_I before Phase II")
        if evidence.get("D_I"):
            raise BankFrozenError(f"Phase II attempted to add {len(evidence['D_I'])} interaction records")
        for d, k in (("D_P", "K_P"), ("D_E", "K_E"), ("D_B", "K_B")):
            self.add(k, evidence.get(d, []))

    # ---- reading ----
    def query(self, name: str, q: Query, filt=None) -> list:
        """Only records usable at `q` (released, in scope, permitted split, causal within the current episode)."""
        q = dataclasses.replace(q, release_cursor=min(q.release_cursor, self.release_cursor))
        return [r for r in self.K[name] if record_usable(r.prov, q) and (filt is None or filt(r))]

    def snapshot(self) -> "KnowledgeBank":
        """Deep, read-only copy (every collection frozen)."""
        s = copy.deepcopy(self); s.freeze(); return s

    def hash(self, name: str | None = None) -> str:
        if name:
            return stable_hash([dataclasses.asdict(r) for r in self.K[name]])
        return stable_hash({k: self.hash(k) for k in self.K})

    def summary(self) -> dict:
        out = {}
        for k, v in self.K.items():
            eps = {(r.prov.task_id, r.prov.outer_episode_id, r.prov.episode_id) for r in v}
            out[k] = {"stored": len(v), "offered": int(self.seen[k]), "distinct_episodes": len(eps),
                      "frozen": k in self.frozen}
        return out

    # ---- persistence ----
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"version": self.version, "K": self.K, "capacity": self.capacity, "seen": dict(self.seen),
                         "release_cursor": self.release_cursor, "frozen": sorted(self.frozen),
                         "rng": self.rng.bit_generator.state, "hash": self.hash()}, f)

    @staticmethod
    def load(path) -> "KnowledgeBank":
        with open(path, "rb") as f:
            d = pickle.load(f)
        if d["version"] != VERSION:
            raise ValueError(f"bank version {d['version']} != {VERSION}")
        b = KnowledgeBank(d["capacity"]); b.K = d["K"]; b.seen = Counter(d["seen"])
        b.release_cursor = d["release_cursor"]; b.frozen = set(d["frozen"]); b.rng.bit_generator.state = d["rng"]
        if b.hash() != d["hash"]:
            raise ValueError("bank hash mismatch after load")
        return b


def mechanism_summary(records, key_fn) -> dict:
    """Mechanism-based summary: counts per key (e.g. (local code, contact code) for bridges)."""
    return dict(Counter(key_fn(r) for r in records))
