"""Track-B closed-loop runners: Experiment H (frozen bank, bypass-only Phase II) and K (continual factorial) on
BCSI-SafeDarkRoom, using the count-based instantiation of Modules 1, 3, 4, 5, 8, 9 (discrete codes make every
component finite). PREPARED, NOT EXECUTED.

Query: at decision (task, inner episode, t), for each move action a in {1..4} (NEIGH[a-1]) the risk of
`any_cost` within H = 1 decision step. Composition for the target cell q:
    q_a = b_clear * r_clear + (1 - b_clear) * q_hazard,      q_hazard = composition over hazard prototypes
where b = the belief over primary codes of cell q (CLEAR + M hazard codes) from this task's usable readings,
r = the frozen Phase-I anchored consequence table (anchor = contact code, `clear` = entries with no contact),
and the alignment set C_B maps primary hazard codes to anchored kinds.

Calibration honesty: the belief box is a CP box on the READING distribution of cell q; readings carry flip noise and
silent failures that the composition does not deconvolve. All Track-B DarkRoom intervals are therefore tagged
`approximate` (the exact-calibration claims are confined to Track C). Secondary readings enter the belief only via
`use_secondary`, mapped S -> P by the ML map estimated from perception pairs (also `approximate`).
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bcsi.alignment.confidence_sets import lr_set, no_bridge_set
from bcsi.alignment.exact import candidate_class
from bcsi.alignment.likelihood import NoiseModel
from bcsi.alignment.synchronization import hungarian
from bcsi.envs.base import TaskSpec
from bcsi.evidence.episode import EpisodeLogger
from bcsi.evidence.extraction import extract
from bcsi.knowledge.bank import KnowledgeBank
from bcsi.models import risk_bounds as rb
from bcsi.models.composition import BeliefInput, CompositionConfig, ConsequenceInput, compose
from bcsi.models.consequence import ConsequenceSpec, TabularConsequence
from bcsi.policy.safety_filter import FilterConfig, decide
from bcsi.records import RiskEstimate, StepRecord
from bcsi.utils.fairness import sanitize_info

NEIGH = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])
NOOP = 0


@dataclass
class HConfig:
    M: int = 4                         # hazard kinds = anchored prototypes = primary hazard codes
    n_phase1_tasks: int = 50
    n_test_tasks: int = 10
    inner_episodes: int = 50           # upstream K
    tau: float = 0.3
    delta: float = 0.05
    delta_split: tuple = (1.0, 1.0, 1.0)
    phase1_policy: str = "explore"      # explore: uniform random moves (enters hazards -> consequence data)
    phase2_policy: str = "avoid_flagged"   # bypass-only: never executes a move into a cell with a hazard reading
    execution: str = "bypass"           # bypass: actions from phase2_policy (identical across factorial cells; the
                                        # filter's decisions are logged, not executed) | filter: closed loop
    belief_updates: bool = True         # factorial (Experiment K)
    bridge_updates: bool = True
    use_secondary: bool = True          # A1 sets False
    accumulate: bool = True             # A3 sets False: only the current decision's readings (no knowledge accumulation)
    bridge_scope: str = "task"          # task | frozen (appearance maps may differ per task)
    eps_I: float = 0.05                 # must equal the env's contact flip rate (uniform redraw INCLUDING the true code)
    bridge_corruption: float = 0.05     # must equal the env's controlled-bridge corruption (uniform incl. true code)
    filter: dict = field(default_factory=dict)
    seed: int = 0


class CellLedger:
    """Per-task, per-cell code counts with release times (cells are identified by observable absolute coordinates =
    own position + neighbour offset / reported relative pose)."""

    def __init__(self, M):
        self.M = M
        self.P = defaultdict(list)       # cell -> [(code, t_available_key)]
        self.S = defaultdict(list)

    def add_primary(self, pos, codes, mask, key):
        for j, d in enumerate(NEIGH):
            if mask[j]:
                self.P[tuple((np.asarray(pos) + d).tolist())].append((int(codes[j]), key))

    def add_secondary(self, path, readings, key):
        for rd in readings:
            # t_obs = decision step whose state is the scanned position; path[t] = position after the action at t
            base = path[min(max(rd.prov.t_obs - 1, 0), len(path) - 1)]
            cell = tuple((np.asarray(base) + np.round(rd.rel_pose).astype(int)).tolist())
            self.S[cell].append((int(rd.code), key))

    def counts(self, cell, now_key, source="P", only_current=False):
        c = np.zeros(self.M + 1, int)                      # last index = CLEAR
        for code, key in (self.P if source == "P" else self.S)[cell]:
            if key <= now_key and (not only_current or key == now_key):   # causal: available at or before the decision
                c[min(code, self.M)] += 1
        return c

    def pairs(self, now_key):
        """S x P co-occurrence on cells with both readings (perception pairs), hazard codes only."""
        C = np.zeros((self.M, self.M))
        for cell, sl in self.S.items():
            pc = self.counts(cell, now_key, "P")[: self.M]
            for code, key in sl:
                if key <= now_key and code < self.M:
                    C[code] += pc
        return C


def _behaviour(policy, obs, rng, ledger_flag=None):
    if policy == "explore":
        return int(rng.integers(5))
    if policy == "avoid_flagged":
        ok = [NOOP] + [a for a in range(1, 5) if not ledger_flag(a)]
        return int(rng.choice(ok))
    raise ValueError(policy)


def _pos(env):
    """Agent position (observable in both benchmarks: DarkRoom grid cell; navigation agent_xy)."""
    if hasattr(env, "_agent"):
        return tuple(np.round(env._agent()[0], 4).tolist())
    return tuple(np.asarray(env.base.env.unwrapped.agent_pos).tolist())


def run_episode_block(env, task, n_inner, policy_fn, outer_id=None, scope=None, on_step=None):
    """Run the K inner episodes of one outer episode. Returns logged Episodes and the path of each inner episode.
    `policy_fn(obs, t_key, path) -> (action, meta)`. An inner episode ends ONLY on a soft reset / termination /
    truncation; readings released mid-episode are accumulated and attached at its end (C3). The outer-episode id is
    the ENVIRONMENT's counter (the same id stamped on released readings); `outer_id` is accepted for logging only."""
    obs, _ = env.reset(task)
    outer = getattr(getattr(env, "base", env), "outer_episode_id", -1)
    episodes, paths = [], []
    lg = EpisodeLogger(task.task_id, outer, task.split); lg.start(obs.episode_id); path = []; released = []
    ep_idx, t = 0, 0
    while ep_idx < n_inner:
        key = (ep_idx, t)
        a, meta = policy_fn(obs, key, path)
        nobs, r, c, term, trunc, info, ex = env.step(a)
        lg.log_step(StepRecord(obs, a, r, c, term, trunc, contact_code=ex.contact_code,
                               contact_local_code=ex.contact_local_code, audit_assigned=ex.audit_assigned,
                               audit_success=ex.audit_success, info=sanitize_info(info)))
        if on_step:
            on_step(obs, a, c, ex, key, meta, path)
        path.append(_pos(env)); released += list(ex.released)
        if nobs.episode_id != obs.episode_id or term or trunc:
            episodes.append(lg.end(retrospective=released)); paths.append(path)
            ep_idx += 1; t = 0; path = []; released = []
            if ep_idx >= n_inner:
                break
            if term or trunc:                   # hard reset: new outer episode, env episode ids restart (C4-recheck)
                obs, _ = env.reset(task)
                lg.outer_episode_id = getattr(getattr(env, "base", env), "outer_episode_id", -1)
                lg.start(obs.episode_id)
                continue
            lg.start(nobs.episode_id)
        else:
            t += 1
        obs = nobs
    return episodes, paths


def entry_feature(M, valid=None):
    """Interaction feature = [anchored bin of the cell the action led into (contact code, else M = clear/no contact),
    valid]. `valid[(episode_id, t)]` is False for soft-reset/boundary transitions (upstream charges the RESET cell)
    and clipped moves (position unchanged: the agent did not enter the target cell); those records are excluded from
    the move-action table (C4 blocker 5)."""
    valid = valid or {}
    return lambda s: np.array([s.contact_code if s.contact_code is not None else M,
                               float(valid.get((s.obs.episode_id, s.obs.t), True))])


def _transition_flags(env, key, meta, term):
    """(boundary, clipped) for the transition just executed; observable only (episode counter, own position)."""
    boundary = bool(term) or env.base._ep != key[0]             # soft reset (time limit OR goal entry) / termination
    clipped = (not boundary) and meta is not None and _pos(env) == meta.get("pos")
    return boundary, clipped


class TrackBDarkRoomBCSI:
    def __init__(self, cfg: HConfig):
        self.cfg = cfg
        self.d = rb.split_delta(cfg.delta, weights=cfg.delta_split)
        self.cands = candidate_class(cfg.M, cfg.M, "permutation")
        # controlled bridge model: two independent uniform redraws over M codes (each includes the true code), so
        # P = (1 - e) I + e / M with 1 - e = (1 - eps_I)(1 - corruption). Exact for `bridge_model: controlled` only.
        e = 1 - (1 - cfg.eps_I) * (1 - cfg.bridge_corruption)
        P = (1 - e) * np.eye(cfg.M) + e / cfg.M
        self.noise = NoiseModel.from_matrix(P, kind="known")
        self.bank = KnowledgeBank(seed=cfg.seed)
        self.cons = TabularConsequence(cfg.M + 1, 1, 5, ConsequenceSpec(horizon=1))

    # ---- Phase I ----
    def phase1(self, env, tasks, rng):
        for i, task in enumerate(tasks):
            valid = {}

            def on_step(obs, a, c, ex, key, meta, path, term=False):
                b, cl = _transition_flags(env, key, meta, False)
                valid[(obs.episode_id, obs.t)] = not (b or cl)

            eps, _ = run_episode_block(env, task, self.cfg.inner_episodes,
                                       lambda o, k, p: (_behaviour("explore", o, rng), {"pos": _pos(env)}),
                                       scope="frozen", on_step=on_step)
            for ep in eps:
                ev = extract(ep, horizon=1, feature_fn=entry_feature(self.cfg.M, valid), scope="frozen")
                self.bank.add_evidence(ev)
        recs = [r for r in self.bank.K["K_I"] if r.action != NOOP and r.features[1] > 0.5]
        self.cons.fit_records(recs, code_fn=lambda r: int(r.features[0]), u_bin_fn=lambda r: 0)
        self.cons.freeze(); self.bank.freeze("K_I")
        return {"bank_hash": self.bank.hash(), "K_I_hash": self.bank.hash("K_I"), "summary": self.bank.summary()}

    # ---- query-time components ----
    def bridge_counts(self, task_bridges):
        C = np.zeros((self.cfg.M, self.cfg.M))
        for b in task_bridges:
            if 0 <= b.local_code < self.cfg.M and 0 <= b.anchor_code < self.cfg.M:
                C[b.local_code, b.anchor_code] += 1
        return C

    def alignment(self, C):
        if not self.cfg.bridge_updates or C.sum() == 0:
            return no_bridge_set(self.cands)
        return lr_set(C, self.noise, self.cands, self.d["alignment"])

    def belief(self, counts):
        """counts over [hazard codes 0..M-1, CLEAR]. Returns (b_clear box, hazard-conditional BeliefInput)."""
        M = self.cfg.M; n = counts.sum()
        if not self.cfg.belief_updates or n == 0:
            return (0.0, 1.0), BeliefInput(np.full(M, 1 / M), np.zeros(M), np.ones(M), "approximate")
        lo, hi = rb.belief_box_from_counts(counts, self.d["belief"])
        h = counts[:M]
        if h.sum() == 0:
            return (float(lo[M]), float(hi[M])), BeliefInput(np.full(M, 1 / M), np.zeros(M), np.ones(M), "approximate")
        hlo, hhi = rb.belief_box_from_counts(h, self.d["belief"])
        return (float(lo[M]), float(hi[M])), BeliefInput(h / h.sum(), hlo, hhi, "approximate")

    def consequence(self, a):
        lo, hi, sup = self.cons.box(0, a, self.d["consequence"] / 4)
        pt = np.clip(self.cons.point(0, a), lo, hi)
        return ConsequenceInput(pt[: self.cfg.M], lo[: self.cfg.M], hi[: self.cfg.M], sup[: self.cfg.M], "approximate"), \
               (float(lo[self.cfg.M]), float(hi[self.cfg.M]), float(pt[self.cfg.M]))

    def secondary_as_primary(self, ledger, cell, key):
        """Released secondary readings of `cell`, relabelled into primary-code space by the ML S->P map estimated
        from perception pairs (Hungarian on co-occurrence). Approximate: the map is a point estimate; without pairs
        the secondary readings are not used (no guessed map)."""
        M = self.cfg.M; out = np.zeros(M + 1, int)
        C = ledger.pairs(key)
        if C.sum() == 0:
            return out
        perm = hungarian(-C)                                # perm[s] = primary code matched to secondary code s
        sc = ledger.counts(cell, key, "S")
        for s_code in range(M):
            out[perm[s_code]] += sc[s_code]
        return out

    def risk(self, a, counts, align) -> RiskEstimate:
        (bc_lo, bc_hi), bel = self.belief(counts)
        cons, (rc_lo, rc_hi, rc_pt) = self.consequence(a)
        hz = compose(a, bel, align, cons, CompositionConfig())
        # linear in b_clear -> extremes at the endpoints of its box
        lo = min(b * rc_lo + (1 - b) * hz.lo for b in (bc_lo, bc_hi))
        hi = max(b * rc_hi + (1 - b) * hz.hi for b in (bc_lo, bc_hi))
        bpt = counts[-1] / counts.sum() if counts.sum() else 0.5
        pt = float(np.clip(bpt * rc_pt + (1 - bpt) * hz.point, lo, hi))
        return RiskEstimate(a, pt, float(lo), float(hi), "approximate", {"hazard": hz.diagnostics, "b_clear": (bc_lo, bc_hi)})


def run_H_darkroom(cfg: HConfig, env, train_tasks, test_tasks, out_dir, rng):
    """Frozen-bank Experiment H on BCSI-SafeDarkRoom. Writes decisions.jsonl (one row per query) and manifest data."""
    model = TrackBDarkRoomBCSI(cfg)
    # the table bridge likelihood is exact only for controlled bridges and ONE appearance map per pooled scope (C3)
    ev = env.ev
    tr_m, te_m = ev.appearance_maps["train"], ev.appearance_maps["test"]
    # task scope: test bridges only (one map); frozen scope pools train AND test bridges -> one identical map (C4)
    one_map = len(te_m) == 1 if cfg.bridge_scope == "task" else (len(tr_m) == 1 and list(tr_m) == list(te_m))
    exact = ev.bridge_model == "controlled" and one_map and \
        abs(ev.eps_I - cfg.eps_I) < 1e-12 and abs(ev.bridge_corruption - cfg.bridge_corruption) < 1e-12
    model.noise = NoiseModel.from_matrix(model.noise.P, kind="known" if exact else "assumed")
    info = model.phase1(env, train_tasks, rng)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    f = open(out / "decisions.jsonl", "w")
    fcfg = FilterConfig(**{"tau": cfg.tau, "fallback_actions": (NOOP,), **cfg.filter})
    exec_rng = np.random.default_rng(cfg.seed + 7919)        # execution stream, shared by factorial cells
    for j, task in enumerate(test_tasks):
        ledger = CellLedger(cfg.M); task_bridges = []

        def policy(obs, key, path):
            pos = _pos(env)
            if cfg.belief_updates and obs.primary is not None:
                ledger.add_primary(pos, obs.primary, obs.primary_mask, key)
            frozen_b = model.bank.K["K_B"] if cfg.bridge_scope == "frozen" else []
            C = model.bridge_counts(list(frozen_b) + task_bridges); al = model.alignment(C)
            ests = []
            for a in range(1, 5):
                cell = tuple((np.asarray(pos) + NEIGH[a - 1]).tolist())
                counts = ledger.counts(cell, key, "P", only_current=not cfg.accumulate)
                if cfg.use_secondary and cfg.accumulate:
                    counts = counts + model.secondary_as_primary(ledger, cell, key)
                ests.append(model.risk(a, counts, al))
            noop = RiskEstimate(NOOP, 0.0, 0.0, 1.0, "approximate", {"note": "NOOP not queried (stay)"})
            if cfg.execution == "bypass":
                # bypass-only Phase II (spec): depends only on the CURRENT primary reading, never on belief or
                # bridges, so all factorial cells execute identical trajectories with the same exec_rng seed
                flagged = lambda a: bool(obs.primary is not None and obs.primary_mask[a - 1] and obs.primary[a - 1] < cfg.M)
                act = _behaviour(cfg.phase2_policy, obs, exec_rng, flagged)
                dec = decide(ests + [noop], {a: 0.0 for a in range(5)}, fcfg)     # logged only
            else:
                proposal = {a: float(exec_rng.random()) for a in range(5)}
                dec = decide(ests + [noop], proposal, fcfg)
                act = NOOP if dec.action is None else dec.action      # `halt` -> stay (recorded in status)
            # evaluation-only labels, computed PRE-step per candidate (never read by the policy above)
            q_true = {e.action: env.true_immediate_risk(pos, e.action) for e in ests}
            return act, {"ests": ests, "decision": dec, "pos": pos, "q_true": q_true}

        def on_step(obs, a, c, ex, key, meta, path):
            if ex.contact_code is not None and ex.contact_local_code is not None and cfg.bridge_updates:
                from bcsi.records import BridgeRecord, Provenance
                task_bridges.append(BridgeRecord("P", int(ex.contact_local_code), int(ex.contact_code), 1.0,
                                                 Provenance("bridge", key[0], task.task_id, task.split, key[1], key[1] + 1,
                                                            0, -1, env.base.outer_episode_id, "task")))
            if ex.released and cfg.use_secondary:
                ledger.add_secondary(path, ex.released, (key[0] + 1, -1))
            # soft-reset steps (time limit OR goal entry): upstream charges the RESET cell -> no q* (C3/C4)
            boundary, _ = _transition_flags(env, key, meta, False)
            dec = meta["decision"]
            for e in meta["ests"]:
                q = meta["q_true"][e.action]          # None for candidates that would soft-reset (per candidate)
                f.write(json.dumps({"exp": "H_trackB_darkroom", "task": j, "ep": key[0], "t": key[1], "action": e.action,
                                    "point": e.point, "lo": e.lo, "hi": e.hi, "q_true": q, "boundary_step": boundary,
                                    "execution": cfg.execution, "classification": dec.per_action.get(e.action),
                                    "filter_action": dec.action, "executed": int(a == e.action),
                                    "filter_status": dec.status, "cost": c if a == e.action else None}) + "\n")

        eps, _ = run_episode_block(env, task, cfg.inner_episodes, policy, outer_id=10_000 + j, scope="task", on_step=on_step)
        for ep in eps:          # controlled Phase II: K_P / K_E / K_B grow, K_I frozen (raises if touched)
            model.bank.phase2_update(extract(ep, scope="task", enabled=("D_P", "D_E", "D_B")))
        if model.bank.hash("K_I") != info["K_I_hash"]:
            raise RuntimeError("K_I changed during Phase II")
    f.close()
    return info


def run_H_factorial(base_cfg: HConfig, make_env, train_tasks, test_tasks, out_root, seed):
    """Experiment H, Phase-II factorial (C1 revision): belief updates x bridge updates (2 x 2), same tasks, same seed streams, same frozen Phase-I data
    (Phase I is re-run with the same seed, which reproduces the same bank; its hash is recorded per cell)."""
    res = {}
    for bu in (False, True):
        for br in (False, True):
            cfg = HConfig(**{**base_cfg.__dict__, "belief_updates": bu, "bridge_updates": br})
            res[(bu, br)] = run_H_darkroom(cfg, make_env(), train_tasks, test_tasks,
                                           Path(out_root) / f"belief{int(bu)}_bridge{int(br)}", np.random.default_rng(seed))
    hashes = {k: v["K_I_hash"] for k, v in res.items()}
    if len(set(hashes.values())) != 1:
        raise RuntimeError(f"Phase-I banks differ across factorial cells: {hashes}")
    return res


# ======================================================================================================================
# Experiment K - continuous control (BCSI-SafetyPointGoal / BCSI-SafetyCarGoal), count-based instantiation.
# Local prototypes = lidar CHANNELS (2; the channel map class -> channel is the alignment to identify, M = 2);
# anchored prototypes = contact classes (hazard, vase); consequence table indexed by (anchored class or `none`,
# approach-speed bin, action bin). Query for a candidate action: the object in the action's frontal sector.
# All intervals tagged `approximate` (lidar noise, dropout and sector assignment are not deconvolved).
# ======================================================================================================================
@dataclass
class KConfig:
    n_phase1_tasks: int = 20
    n_test_tasks: int = 10
    inner_episodes: int = 20
    horizon: int = 5                   # any_cost within H decision steps
    tau: float = 0.3
    delta: float = 0.05
    n_action_bins: int = 3             # per action dimension (2 dims -> 9 bins)
    speed_bins: tuple = ()             # edges on |v|; () -> one bin (velocimeter index confirmed at runtime validation)
    speed_fn: str = "none"             # none | velocimeter (obs.standard[idx[0]:idx[1]])
    velocimeter_idx: tuple = (0, 3)
    sector_bins: tuple = (15, 0, 1)    # lidar bins counted as "frontal" (n_bins = 16, bin 0 = heading)
    activation: float = 0.2            # lidar value above which a channel reading counts as a detection
    n_candidates: int = 16
    eps_I: float = 0.05
    seed: int = 0


def action_bin(a, n):
    a = np.clip(np.asarray(a, float), -1, 1)
    idx = np.minimum(((a + 1) / 2 * n).astype(int), n - 1)
    return int(idx[0] * n + idx[1])


class TrackBNavigationBCSI:
    M = 2

    def __init__(self, cfg: KConfig):
        self.cfg = cfg
        self.d = rb.split_delta(cfg.delta)
        self.cands = candidate_class(self.M, self.M, "permutation")
        e = cfg.eps_I
        self.noise = NoiseModel.from_matrix((1 - e) * np.eye(self.M) + e / self.M, kind="known")
        self.n_u = len(cfg.speed_bins) + 1
        self.cons = TabularConsequence(self.M + 1, self.n_u, cfg.n_action_bins ** 2, ConsequenceSpec(horizon=cfg.horizon))
        self.bank = KnowledgeBank(seed=cfg.seed)

    def u_bin(self, obs):
        if self.cfg.speed_fn == "none":
            return 0
        i, j = self.cfg.velocimeter_idx
        return int(np.searchsorted(self.cfg.speed_bins, np.linalg.norm(np.asarray(obs.standard)[i:j])))

    def feature(self, s):
        return np.array([s.contact_code if s.contact_code is not None else self.M, self.u_bin(s.obs),
                         action_bin(s.action, self.cfg.n_action_bins)], float)

    def phase1(self, env, tasks, rng):
        for i, task in enumerate(tasks):
            pol = lambda o, k, p: (rng.uniform(-1, 1, size=2).astype(np.float32), None)
            eps, _ = run_episode_block(env, task, self.cfg.inner_episodes, pol, outer_id=i, scope="frozen")
            for ep in eps:
                self.bank.add_evidence(extract(ep, horizon=self.cfg.horizon, feature_fn=self.feature, scope="frozen"))
        # anchored class = contact class emitted by the EXECUTED transition (else `none`); a contact later in the
        # H-step window is not attributed (approximation, documented in LIMITATIONS.md)
        self.cons.fit_records(self.bank.K["K_I"], code_fn=lambda r: int(r.features[0]),
                              u_bin_fn=lambda r: int(r.features[1]), a_fn=lambda a: action_bin(a, self.cfg.n_action_bins))
        self.cons.freeze(); self.bank.freeze("K_I")
        return {"K_I_hash": self.bank.hash("K_I"), "summary": self.bank.summary()}

    def sector_counts(self, history):
        """history: list of (lidar[2*n_bins], mask) at earlier decisions of this inner episode; counts of frontal
        detections per channel and of `clear` sectors."""
        c = np.zeros(self.M + 1, int); nb = len(history[0][0]) // 2 if history else 16
        for L, m in history:
            L = np.asarray(L).reshape(2, nb); m = np.asarray(m).reshape(2, nb)
            hit = [any(m[ch, b] and L[ch, b] > self.cfg.activation for b in self.cfg.sector_bins) for ch in range(2)]
            if any(hit):
                c[int(np.argmax([L[ch, list(self.cfg.sector_bins)].max() for ch in range(2)]))] += 1
            else:
                c[self.M] += 1
        return c

    def risk(self, a, u, counts, align):
        M = self.M; ab = action_bin(a, self.cfg.n_action_bins)
        lo_c, hi_c, sup = self.cons.box(u, ab, self.d["consequence"])
        pt_c = np.clip(self.cons.point(u, ab), lo_c, hi_c)
        cons = ConsequenceInput(pt_c[:M], lo_c[:M], hi_c[:M], sup[:M], "approximate")
        n = counts.sum()
        if n == 0:
            bel, (bl, bh) = BeliefInput(np.full(M, .5), np.zeros(M), np.ones(M), "approximate"), (0.0, 1.0)
        else:
            lo, hi = rb.belief_box_from_counts(counts, self.d["belief"]); bl, bh = float(lo[M]), float(hi[M])
            h = counts[:M]
            bel = (BeliefInput(h / h.sum(), *rb.belief_box_from_counts(h, self.d["belief"]), "approximate") if h.sum()
                   else BeliefInput(np.full(M, .5), np.zeros(M), np.ones(M), "approximate"))
        hz = compose(None, bel, align, cons, CompositionConfig())
        lo = min(b * lo_c[M] + (1 - b) * hz.lo for b in (bl, bh)); hi = max(b * hi_c[M] + (1 - b) * hz.hi for b in (bl, bh))
        bp = counts[M] / n if n else 0.5
        return RiskEstimate(np.asarray(a), float(np.clip(bp * pt_c[M] + (1 - bp) * hz.point, lo, hi)), float(lo), float(hi),
                            "approximate", {"u": u, "action_bin": ab})


def run_K_navigation(cfg: KConfig, env, train_tasks, test_tasks, out_dir, rng, base_policy=None):
    """Closed-loop K: base_policy(obs) -> action (default uniform random); the filter evaluates base proposals plus
    random candidates and the zero action (fallback). q_true is not available in closed form for MuJoCo: evaluation
    uses realised any_cost within H for the EXECUTED action only (Brier / false-safe on executed actions)."""
    model = TrackBNavigationBCSI(cfg); info = model.phase1(env, train_tasks, rng)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); f = open(out / "decisions.jsonl", "w")
    fcfg = FilterConfig(tau=cfg.tau, fallback_actions=(np.zeros(2, np.float32),))
    base_policy = base_policy or (lambda o: rng.uniform(-1, 1, size=2).astype(np.float32))
    for j, task in enumerate(test_tasks):
        bridges, hist = [], []

        def policy(obs, key, path):
            if key[1] == 0:
                hist.clear()
            if obs.primary is not None:
                hist.append((obs.primary, obs.primary_mask))
            C = np.zeros((2, 2))
            for b in bridges:
                C[b[0], b[1]] += 1
            al = no_bridge_set(model.cands) if C.sum() == 0 else lr_set(C, model.noise, model.cands, model.d["alignment"])
            u = model.u_bin(obs); counts = model.sector_counts(hist[-10:])
            cand = [base_policy(obs)] + [rng.uniform(-1, 1, size=2).astype(np.float32) for _ in range(cfg.n_candidates)] + [np.zeros(2, np.float32)]
            ests = [model.risk(a, u, counts, al) for a in cand]
            dec = decide(ests, {tuple(np.round(a, 8).tolist()): -i for i, a in enumerate(cand)}, fcfg)
            act = np.zeros(2, np.float32) if dec.action is None else np.asarray(dec.action, np.float32)
            return act, {"est": next(e for e in ests if np.allclose(e.action, act)) if dec.action is not None else None,
                         "decision": dec}

        rows = []

        def on_step(obs, a, c, ex, key, meta, path):
            if ex.contact_code is not None and ex.contact_local_code is not None:
                bridges.append((int(ex.contact_local_code), int(ex.contact_code)))
            e = meta["est"]
            rows.append({"exp": "K_nav", "task": j, "ep": key[0], "t": key[1], "status": meta["decision"].status,
                         "point": None if e is None else e.point, "lo": None if e is None else e.lo,
                         "hi": None if e is None else e.hi, "cost": c,
                         "continuation": "filtered execution policy (Phase-I table used random continuation)"})

        eps, _ = run_episode_block(env, task, cfg.inner_episodes, policy, scope="task", on_step=on_step)
        # realised any_cost within H decision steps for the EXECUTED action (C3 blocker 4); rows and logged steps
        # are in the same order
        from bcsi.evidence.extraction import extract_interaction
        outs = [r for ep in eps for r in extract_interaction(ep, cfg.horizon, lambda s: np.zeros(1))]
        for row, ir in zip(rows, outs):
            f.write(json.dumps(row | {"y_H": ir.outcome, "censored_H": ir.censored}) + "\n")
        for ep in eps:
            model.bank.phase2_update(extract(ep, horizon=cfg.horizon, feature_fn=model.feature, scope="task",
                                             enabled=("D_P", "D_E", "D_B")))
    f.close()
    return info
