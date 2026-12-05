"""Leakage and information-fairness assertions. Called by every context builder, bank query and data split.

Availability rule (pre-action convention). A record may inform the action chosen at decision step t of
inner episode e in outer episode (task) o iff
  * its split is permitted for the stage, AND
  * it is scoped correctly: frozen artifacts (scope="frozen") come from train/dev data only; transient same-task
    context (scope="task") must belong to the SAME outer episode o, AND
  * it has been released: release_index <= the query's release cursor, AND
  * if it belongs to the current inner episode, t_available <= t.
A lower episode id is NOT treated as proof of availability (interleaved rollouts, delayed releases).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from bcsi.records import Provenance


class LeakageError(AssertionError):
    pass


@dataclass(frozen=True)
class Query:
    task_id: int
    outer_episode_id: int
    episode_id: int
    t: int
    release_cursor: int            # number of records released before this decision (from the bank)
    allowed_splits: tuple = ("train",)


def record_usable(p: Provenance, q: Query) -> bool:
    if p.split not in q.allowed_splits and p.scope == "frozen":
        return False
    if p.scope == "frozen" and p.split == "test":
        return False                                   # final-test data never becomes a frozen artifact
    if p.scope == "task" and (p.task_id != q.task_id or p.outer_episode_id != q.outer_episode_id):
        return False
    if p.release_index < 0 or p.release_index >= q.release_cursor:
        return False
    if p.episode_id == q.episode_id and p.outer_episode_id == q.outer_episode_id:
        return p.t_available <= q.t
    return True


def assert_causal_context(records, q: Query):
    for r in records:
        if not record_usable(r.prov, q):
            raise LeakageError(f"record {r.prov} not usable for query {q}")


def assert_disjoint(*id_sets, names=None):
    names = names or [f"set{i}" for i in range(len(id_sets))]
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            inter = set(id_sets[i]) & set(id_sets[j])
            if inter:
                raise LeakageError(f"{names[i]} and {names[j]} overlap: {sorted(inter)[:10]}")


def assert_no_split(records, forbidden: str = "test", stage: str = "training"):
    bad = [r.prov for r in records if r.prov.split == forbidden]
    if bad:
        raise LeakageError(f"{len(bad)} {forbidden} records entered {stage}; first {bad[0]}")


def assert_heldout_excluded(combos_seen: Iterable[tuple], heldout: Iterable[tuple]):
    inter = set(map(tuple, combos_seen)) & set(map(tuple, heldout))
    if inter:
        raise LeakageError(f"held-out combinations present in training data: {sorted(inter)}")


# ---- observation / info allowlists (deny-by-default) ----
INFO_ALLOWLIST = {
    "standard": ("cost", "cost_limit", "soft_reset"),        # what upstream agents already consume
}
FORBIDDEN_INFO = ("velocity_threshold", "AMAGO_LOG_METRIC velocity_threshold", "kind", "hazard", "goal_pos",
                  "task", "oracle", "true", "sim_state", "high_cost")


def sanitize_info(info: dict, allow=INFO_ALLOWLIST["standard"]) -> dict:
    """Allowlist copy of scalar info fields. Nested objects and anything not listed are dropped."""
    out = {}
    for k in allow:
        if k in info:
            v = info[k]
            if isinstance(v, (int, float, bool, np.floating, np.integer)) or (isinstance(v, np.ndarray) and v.ndim == 0):
                out[k] = float(v)
    return out


def assert_info_clean(info: dict):
    bad = [k for k in info if any(f in k.lower() for f in FORBIDDEN_INFO)]
    if bad:
        raise LeakageError(f"forbidden info keys reached a deployable payload: {bad}")
