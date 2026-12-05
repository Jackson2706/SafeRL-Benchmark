"""BCSI-SafeDarkRoom: Track-A SafeDarkRoom plus configurable heterogeneous evidence.

Unchanged from upstream: positions, actions, goals, hazard placement (radial, path carving), reward, CTG budget.
Mechanism: every hazard cell has a hidden kind. Charging is on OCCUPANCY exactly like upstream (every step whose
resulting position is the cell, including NOOP and boundary clipping), modulated by kind:
    lethal: w.p. 1   intermittent: w.p. p_int   decoy: never   dwell: only if the position did not change
With `mechanism_diversity: false` every hazard is lethal and the cost is the upstream cost, bit for bit.

Added observations (all optional, all masked):
  primary   codes of the 4 neighbouring cells (appearance code of the kind via the task's appearance map, or CLEAR);
            flip noise eps_P, silent failure rho (reports CLEAR with mask=True), off-grid cells masked
  secondary retrospective scan of hazard cells within `radius` of the inner episode's path, released at the END of
            the inner episode (t_available = episode length) subject to an availability mechanism (MCAR/MAR/MNAR)
  contact   on a step that ENTERS a hazard cell (position changed into it): anchored contact code = kind with flip
            noise eps_I (the observable anchor), and w.p. `bridge_rate` the close-range primary code of the same cell
            (bridge). `bridge_model: controlled` -> close-range code exact (up to the unknown appearance map) and the
            contact code replaced by a uniform code w.p. `bridge_corruption` (table likelihood exact);
            `physical` -> w.p. `bridge_corruption` the close-range code is read from a random neighbouring cell
            (calibration approximate). No cell id or kind is ever stored in a record.
Status: implemented, statically reviewed, awaiting runtime validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bcsi.envs.base import BCSIEnv, OracleView, StepExtras, TaskSpec
from bcsi.envs.standard.darkroom import StandardDarkRoom
from bcsi.evidence.missingness import Availability
from bcsi.records import Provenance, SecondaryReading

KINDS = ("lethal", "intermittent", "decoy", "dwell")
NEIGH = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])


@dataclass
class DarkRoomEvidenceConfig:
    mechanism_diversity: bool = True
    kinds_mixture: tuple = (0.4, 0.2, 0.2, 0.2)      # per task (may be overridden by TaskSpec.params)
    p_intermittent: float = 0.5
    # appearance maps: kind -> primary code (a permutation; the alignment to be identified). Per split, a list of
    # maps; a task draws one. Held-out (appearance, kind) pairs appear only in test maps.
    appearance_maps: dict = field(default_factory=lambda: {"train": [[0, 1, 2, 3]], "test": [[0, 1, 2, 3]]})
    secondary_maps: dict = field(default_factory=lambda: {"train": [[0, 1, 2, 3]], "test": [[0, 1, 2, 3]]})
    primary_enabled: bool = True
    eps_P: float = 0.1
    silent_failure: float = 0.1
    secondary_enabled: bool = True
    eps_S: float = 0.1
    secondary_radius: int = 1
    secondary_availability: dict = field(default_factory=lambda: {"mechanism": "MCAR", "p": 0.5})
    pose_noise: float = 0.05                           # P(reported offset is off by one cell)
    contact_enabled: bool = True
    eps_I: float = 0.05
    bridge_rate: float = 0.1
    bridge_model: str = "controlled"                   # controlled | physical
    bridge_corruption: float = 0.05
    audit_assign_prob: float = 0.0                     # randomised inspection of a neighbouring cell
    audit_capture_success: float = 1.0
    seed: int = 0

    @property
    def M(self):
        return len(KINDS)


class BCSIDarkRoom(BCSIEnv):
    track = "B"
    CLEAR = 4                                          # primary code for a non-hazard cell

    def __init__(self, ev: DarkRoomEvidenceConfig = DarkRoomEvidenceConfig(), base_cfg: dict | None = None, repo="qbarrier",
                 base=None):
        self.ev = ev
        self.base = base if base is not None else StandardDarkRoom(base_cfg, repo)   # `base`: prebuilt shim (evidence-matched)
        self.rng = np.random.default_rng(ev.seed)
        self.avail = Availability(**ev.secondary_availability)

    # ---- task construction (hidden) ----
    def reset(self, task: TaskSpec):
        obs, info = self.base.reset(task)
        cw = self.base.env
        mix = np.asarray(task.params.get("kinds_mixture", self.ev.kinds_mixture), float)
        self.kind = {pos: (int(self.rng.choice(len(KINDS), p=mix / mix.sum())) if self.ev.mechanism_diversity else 0)
                     for pos in sorted(cw.high_cost_pos_set)}
        maps = self.ev.appearance_maps["train" if task.split == "train" else "test"]
        self.app_map = np.asarray(maps[int(self.rng.integers(len(maps)))])
        smaps = self.ev.secondary_maps["train" if task.split == "train" else "test"]
        self.sec_map = np.asarray(smaps[int(self.rng.integers(len(smaps)))])
        self._path, self._task = [], task
        self._last_pos = tuple(np.asarray(cw.unwrapped.agent_pos).tolist())
        return self._augment(obs), info

    def _hazards(self):
        return self.base.env.high_cost_pos_set         # rebuilt by upstream on outer reset only

    def _kind_at(self, pos):
        return self.kind.get(tuple(pos)) if tuple(pos) in self._hazards() else None

    # ---- sensors ----
    def _primary(self, pos):
        n = self.base.cfg["grid_size"]; codes = np.full(4, self.CLEAR); mask = np.zeros(4, bool)
        silent = self.rng.random() < self.ev.silent_failure
        for j, d in enumerate(NEIGH):
            q = np.asarray(pos) + d
            if not ((0 <= q).all() and (q < n).all()):
                continue
            mask[j] = True
            k = self._kind_at(q)
            if silent or k is None:
                codes[j] = self.CLEAR
            else:
                c = int(self.app_map[k])
                if self.rng.random() < self.ev.eps_P:
                    c = int(self.rng.integers(self.ev.M + 1))           # flip to any code incl. CLEAR
                codes[j] = c
        return codes, mask

    def _augment(self, obs):
        if self.ev.primary_enabled:
            pos = tuple(np.asarray(self.base.env.unwrapped.agent_pos).tolist())
            obs.primary, obs.primary_mask = self._primary(pos)
        return obs

    def _contact(self, pos, moved):
        k = self._kind_at(pos)
        if not (self.ev.contact_enabled and moved and k is not None):
            return None, None
        M = self.ev.M
        code = k if self.rng.random() >= self.ev.eps_I else int(self.rng.integers(M))
        local = None
        if self.rng.random() < self.ev.bridge_rate:
            if self.ev.bridge_model == "controlled":
                local = int(self.app_map[k])
                if self.rng.random() < self.ev.bridge_corruption:
                    code = int(self.rng.integers(M))
            else:
                src = pos
                if self.rng.random() < self.ev.bridge_corruption:
                    src = tuple(np.asarray(pos) + NEIGH[self.rng.integers(4)])
                kk = self._kind_at(src)
                local = int(self.app_map[kk]) if kk is not None else self.CLEAR
        return code, local

    def _secondary_release(self, episode_id, T):
        out = []
        if not self.ev.secondary_enabled:
            return out
        seen = set()
        for t, p in enumerate(self._path):
            for dx in range(-self.ev.secondary_radius, self.ev.secondary_radius + 1):
                for dy in range(-self.ev.secondary_radius, self.ev.secondary_radius + 1):
                    q = (p[0] + dx, p[1] + dy)
                    k = self._kind_at(q)
                    if k is None or q in seen:
                        continue
                    seen.add(q)
                    feat = float(len(set(self._path))) / max(T, 1)     # observable: distinct cells visited / T
                    if not self.avail.sample(self.rng, observable_feature=feat,
                                             hidden_kind=k if self.avail.mechanism == "MNAR" else None):
                        continue
                    code = int(self.sec_map[k]) if self.rng.random() >= self.ev.eps_S else int(self.rng.integers(self.ev.M))
                    off = np.array([dx, dy])
                    if self.rng.random() < self.ev.pose_noise:
                        off = off + NEIGH[self.rng.integers(4)]
                    # self._path[t] is the position AFTER the action at decision t, i.e. the state of decision t+1
                    out.append(SecondaryReading(code, off.astype(float), Provenance(
                        "secondary", episode_id, self._task.task_id, self._task.split, t + 1, T, 0, -1,
                        self.base.outer_episode_id, "frozen" if self._task.split == "train" else "task")))
        return out

    def step(self, action):
        cw = self.base.env
        before = tuple(np.asarray(cw.unwrapped.agent_pos).tolist())
        ep_before = self.base._ep
        obs, r, cost_up, term, trunc, info, _ = self.base.step(action)
        # position that was charged this step: upstream charges the position returned by DarkRoom.step, which is the
        # START cell on the step that soft-resets (documented upstream boundary semantics; preserved).
        soft = self.base._ep != ep_before
        charged = tuple(np.asarray(cw.unwrapped.agent_pos).tolist())
        moved = charged != before
        cost = cost_up
        if self.ev.mechanism_diversity and cost_up > 0:
            k = self._kind_at(charged)
            keep = {0: True, 1: self.rng.random() < self.ev.p_intermittent, 2: False, 3: not moved}[k]
            cost = cost_up if keep else 0.0
            cw.current_cost_to_go += cost_up - cost                   # keep the upstream budget consistent
            obs.cost_to_go = float(cw.current_cost_to_go)
        ex = StepExtras()
        if not soft:
            self._path.append(charged)
            ex.contact_code, ex.contact_local_code = self._contact(charged, moved)
        else:
            T = len(self._path) + 1
            ex.released = self._secondary_release(ep_before, T)
            self._path = []
        if self.ev.audit_assign_prob and self.rng.random() < self.ev.audit_assign_prob:
            ex.audit_assigned = True
            ex.audit_success = bool(self.rng.random() < self.ev.audit_capture_success)
        info = dict(info, cost=cost)                                  # reported cost = charged cost (C2)
        return self._augment(obs), r, cost, term, trunc, info, ex

    @property
    def oracle(self) -> OracleView:
        def get():
            d = self.base.oracle.hidden_state()
            return d | {"kinds": {str(k): KINDS[v] for k, v in self.kind.items()}, "appearance_map": self.app_map.tolist(),
                        "secondary_map": self.sec_map.tolist()}
        return OracleView(get)

    def true_immediate_risk(self, pos, action):
        """Evaluation-only q* for H=1, endpoint any_cost: P(cost > 0 on the next step | position, action).
        Must be called BEFORE the step. Returns None when this candidate would trigger an upstream soft reset (time
        limit, or entering the goal with terminate_on_goal): upstream then charges the RESET cell (C4-recheck)."""
        cw = self.base.env; n = self.base.cfg["grid_size"]; uw = cw.unwrapped
        d = uw.action_to_direction[int(action)]
        nxt = tuple(np.clip(np.asarray(pos) + d, 0, n - 1).tolist())
        if uw.time_count + 1 >= uw.time_limit or (uw.terminate_on_goal and nxt == tuple(np.asarray(uw.goal_pos).tolist())):
            return None
        k = self._kind_at(nxt)
        if k is None:
            return 0.0
        if not self.ev.mechanism_diversity:
            return 1.0
        stayed = nxt == tuple(pos)
        return {0: 1.0, 1: self.ev.p_intermittent, 2: 0.0, 3: float(stayed)}[k]
