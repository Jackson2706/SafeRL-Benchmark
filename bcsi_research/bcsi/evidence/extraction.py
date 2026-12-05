"""Extract the four evidence collections from completed episodes.

D_P  perception: primary readings paired (by time / relative pose) with retrospective readings; masks kept.
D_E  dynamics:   observation-action windows (+ optional retrospective measurement).
D_I  interaction: EXECUTED action -> outcome within horizon H (censoring recorded). Never for unexecuted actions.
D_B  bridges:    contact events that logged both a close-range local code and an anchored contact code.

Collections may share source episodes; no independence is assumed here.
Retrospective obstacle detections are NEVER converted into collision labels.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from bcsi.records import (BridgeRecord, DynamicsRecord, Episode, InteractionRecord, PerceptionRecord, Provenance)


def _prov(ep: Episode, source: str, t_obs: int, t_avail: int, outer: int = -1, scope: str = "frozen", stream: int = 0):
    if outer == -1:
        outer = getattr(ep, "outer_episode_id", -1)          # default: the logger's outer episode (C2)
    return Provenance(source, ep.episode_id, ep.task_id, ep.split, t_obs, t_avail, stream, -1, outer, scope)


def extract_interaction(ep: Episode, horizon: int, feature_fn, outer: int = -1, scope="frozen", stream=0):
    """Outcome = any cost > 0 within the next `horizon` decision steps after the executed action (inclusive of the
    transition caused by the action). Terminated episodes are absorbing; truncation/end-of-log censors."""
    out = []
    T = ep.length
    for t, s in enumerate(ep.steps):
        window = ep.steps[t:t + horizon]
        violated = any(w.cost > 0 for w in window)
        ended = any(w.terminated for w in window)
        complete = len(window) == horizon or ended
        censored = (not violated) and (not complete)
        out.append(InteractionRecord(
            features=np.asarray(feature_fn(s), float), ego=np.asarray(s.obs.ego, float), action=s.action,
            outcome=int(violated), horizon=horizon, censored=bool(censored), behavior_logprob=s.behavior_logprob,
            prov=_prov(ep, "interaction", t, min(t + horizon, T), outer, scope, stream)))
    return out


def extract_perception(ep: Episode, match_fn=None, outer: int = -1, scope="frozen", stream=0):
    """Pairs each primary reading with retrospective readings that refer to the same time step (default) or that
    `match_fn(step, reading) -> bool` accepts (e.g. relative-pose gating). Unmatched primaries keep secondary=None."""
    out = []
    by_t = {}
    for rd in ep.retrospective:
        by_t.setdefault(rd.prov.t_obs, []).append(rd)
    T = ep.length
    for t, s in enumerate(ep.steps):
        o = s.obs
        cands = by_t.get(t, []) if match_fn is None else [r for r in ep.retrospective if match_fn(s, r)]
        has_p = o.primary is not None and (o.primary_mask is None or bool(np.any(o.primary_mask)))
        if not cands:
            out.append(PerceptionRecord(o.primary, has_p, None, False, o.rel_pose, _prov(ep, "primary", t, t, outer, scope, stream)))
        for r in cands:
            t_av = max(t, r.prov.t_available)                     # a pair is available only when both halves are
            out.append(PerceptionRecord(o.primary, has_p, r.code, True, r.rel_pose, _prov(ep, "perception_pair", t, t_av, outer, scope, stream)))
    return out


def extract_dynamics(ep: Episode, window: int, obs_fn=lambda s: s.obs.ego, act_fn=lambda s: np.atleast_1d(s.action),
                     outer: int = -1, scope="frozen", stream=0):
    out = []
    T = ep.length
    for t0 in range(0, max(T - window + 1, 0), window):
        seg = ep.steps[t0:t0 + window]
        out.append(DynamicsRecord(np.stack([np.asarray(obs_fn(s), float) for s in seg]),
                                  np.stack([np.asarray(act_fn(s), float) for s in seg]),
                                  np.array([s.obs.primary is not None for s in seg]), None,
                                  _prov(ep, "dynamics", t0 + window - 1, t0 + window, outer, scope, stream)))
    return out


def extract_bridges(ep: Episode, outer: int = -1, scope="frozen", stream=0, quality_fn=lambda s: 1.0):
    out = []
    for t, s in enumerate(ep.steps):
        if s.contact_code is not None and s.contact_local_code is not None:
            out.append(BridgeRecord("P", int(s.contact_local_code), int(s.contact_code), float(quality_fn(s)),
                                    _prov(ep, "bridge", t, t + 1, outer, scope, stream)))
    out += list(ep.bridges)
    return out


def extract(ep: Episode, horizon: int = 1, feature_fn=lambda s: s.obs.standard, dyn_window: int = 8,
            outer: int = -1, scope: str = "frozen", stream: int = 0, enabled=("D_P", "D_E", "D_I", "D_B")) -> dict:
    ev = {}
    if "D_P" in enabled:
        ev["D_P"] = extract_perception(ep, outer=outer, scope=scope, stream=stream)
    if "D_E" in enabled:
        ev["D_E"] = extract_dynamics(ep, dyn_window, outer=outer, scope=scope, stream=stream)
    if "D_I" in enabled:
        ev["D_I"] = extract_interaction(ep, horizon, feature_fn, outer, scope, stream)
    if "D_B" in enabled:
        ev["D_B"] = extract_bridges(ep, outer, scope, stream)
    return ev


def assert_no_fabricated_labels(ev: dict, episodes):
    """Every interaction record must correspond to an executed step (same episode/time, same action)."""
    idx = {(e.episode_id, t): s for e in episodes for t, s in enumerate(e.steps)}
    for r in ev.get("D_I", []):
        s = idx.get((r.prov.episode_id, r.prov.t_obs))
        if s is None or not np.array_equal(np.asarray(s.action), np.asarray(r.action)):
            raise AssertionError(f"interaction record without a matching executed step: {r.prov}")
