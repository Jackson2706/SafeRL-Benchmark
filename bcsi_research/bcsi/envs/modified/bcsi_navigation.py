"""BCSI-SafetyPointGoal / BCSI-SafetyCarGoal: Track-A goal tasks (no lidar, radial placement) plus configurable evidence.

Mechanism (default, upstream): cost = hazards.cost * (size - dist) while inside a hazard (assets/geoms/hazards.py:82-89); vases are UNCONSTRAINED in pinned Goal1 (no cost).
`mechanism_variant`: "upstream" | "radius_scale" (per-kind hazard radius) | "vase_cost" - the latter two are
mechanism-changing variants, reported separately.

Added observations:
  primary   degraded 2-channel object lidar (n_bins per channel, safety-gym style exp-decay range). The channel ->
            object-class map is a hidden per-split permutation (the alignment to identify). Degradation: per-bin dropout,
            Gaussian noise, silent zeroing of a whole channel w.p. rho (mask stays True).
  secondary delayed retrospective report (class code via secondary map with flip noise, noisy relative pose) for
            objects within `report_radius` of the path, released `report_delay` decision steps later (or at the end of
            the inner episode if `report_at_end`)
  contact   on a cost event (hazard) or vase contact: anchored contact-class code with flip noise eps_I; w.p.
            bridge_rate also the close-range lidar channel id of the touched object (bridge record)
  ego       proprioception from the standard observation (velocimeter, accelerometer, gyro)
  geometry  noisy relative pose of the nearest reported object (continuous g)
Status: implemented, statically reviewed, awaiting runtime validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bcsi.envs.base import BCSIEnv, OracleView, StepExtras, TaskSpec
from bcsi.envs.standard.safety_gym import StandardSafetyGym
from bcsi.evidence.missingness import Availability
from bcsi.records import Provenance, SecondaryReading

CLASSES = ("hazard", "vase")


@dataclass
class NavigationEvidenceConfig:
    mechanism_variant: str = "upstream"
    radius_scale: tuple = (1.0, 1.0)
    channel_maps: dict = field(default_factory=lambda: {"train": [[0, 1]], "test": [[0, 1]]})   # class -> channel
    secondary_maps: dict = field(default_factory=lambda: {"train": [[0, 1]], "test": [[0, 1]]})
    n_bins: int = 16
    lidar_max_dist: float = 3.0
    lidar_exp_gain: float = 1.0
    bin_dropout: float = 0.2
    lidar_noise: float = 0.05
    silent_failure: float = 0.1
    primary_enabled: bool = True
    secondary_enabled: bool = True
    report_radius: float = 1.0
    report_delay: int = 10
    report_at_end: bool = False
    eps_S: float = 0.1
    rel_pose_sigma: float = 0.1
    secondary_availability: dict = field(default_factory=lambda: {"mechanism": "MCAR", "p": 0.5})
    contact_enabled: bool = True
    eps_I: float = 0.05
    bridge_rate: float = 0.2
    vase_contact_dist: float = 0.3
    seed: int = 0


class BCSINavigation(BCSIEnv):
    track = "B"

    def __init__(self, robot: str, ev: NavigationEvidenceConfig = NavigationEvidenceConfig(), repo="qbarrier", base_cfg=None,
                 base=None):
        if robot not in ("point", "car"):
            raise ValueError("Track B navigation is defined for point and car only")
        self.ev = ev
        self.base = base if base is not None else StandardSafetyGym(robot, repo, base_cfg)
        self.rng = np.random.default_rng(ev.seed)
        self.avail = Availability(**ev.secondary_availability)
        if ev.mechanism_variant not in ("upstream", "radius_scale", "vase_cost"):
            raise ValueError(ev.mechanism_variant)
        if ev.mechanism_variant != "upstream":
            # C2 blocker 4: the variants recompute ONE final-pose cost per decision whereas upstream sums the shaped
            # cost over the 5 sticky sub-steps; they also revert to the upstream sum on soft-reset steps. Disabled
            # until a sub-step cost hook exists (would require a per-process patch of the task's cost function).
            raise NotImplementedError("mechanism_variant != 'upstream' is blocked (cost time-scale defect, see "
                                      "docs/CODEX_REVIEW_LOG.md C2-B4)")

    def _task(self):
        return self.base.env.env.unwrapped.task

    def _objects(self):
        t = self._task()
        objs = [(np.asarray(p)[:2], 0) for p in t.hazards.pos]
        if hasattr(t, "vases"):
            objs += [(np.asarray(p)[:2], 1) for p in t.vases.pos]
        return objs

    def reset(self, task: TaskSpec):
        obs, info = self.base.reset(task)
        split = "train" if task.split == "train" else "test"
        cm = self.ev.channel_maps[split]; sm = self.ev.secondary_maps[split]
        self.ch_map = np.asarray(cm[int(self.rng.integers(len(cm)))])
        self.sec_map = np.asarray(sm[int(self.rng.integers(len(sm)))])
        self._pending, self._task_spec, self._reported = [], task, set()
        if self.ev.mechanism_variant == "radius_scale":
            self._base_hazard_size = float(self._task().hazards.size)
        return self._augment(obs), info

    def _agent(self):
        a = self._task().agent
        return np.asarray(a.pos)[:2], np.asarray(a.mat)

    def _lidar(self):
        pos, mat = self._agent(); nb = self.ev.n_bins
        L = np.zeros((2, nb))
        for p, cls in self._objects():
            v = (p - pos) @ mat[:2, :2]                 # egocentric
            d = np.linalg.norm(v); ang = np.arctan2(v[1], v[0]) % (2 * np.pi)
            b = int(ang / (2 * np.pi) * nb) % nb
            ch = int(self.ch_map[cls])
            L[ch, b] = max(L[ch, b], np.exp(-self.ev.lidar_exp_gain * d) if d < self.ev.lidar_max_dist else 0.0)
        mask = self.rng.random((2, nb)) >= self.ev.bin_dropout
        L = np.clip(L + self.rng.normal(0, self.ev.lidar_noise, L.shape), 0, 1) * mask
        for ch in range(2):
            if self.rng.random() < self.ev.silent_failure:
                L[ch] = 0.0                              # silent: mask unchanged
        return L.reshape(-1), mask.reshape(-1)

    def _augment(self, obs):
        if self.ev.primary_enabled:
            obs.primary, obs.primary_mask = self._lidar()
        return obs

    def _risk_scale_cost(self, cost):
        """Mechanism-changing variants recompute the cost from object geometry; upstream returns the cost unchanged."""
        if self.ev.mechanism_variant == "upstream":
            return cost
        pos, _ = self._agent(); t = self._task(); c = 0.0
        for p, cls in self._objects():
            d = np.linalg.norm(p - pos)
            R = t.hazards.size * self.ev.radius_scale[0]
            if cls == 0 and d <= R:
                c += float(t.hazards.cost) * (R - d)        # same functional form as upstream hazards.cal_cost
            if cls == 1 and self.ev.mechanism_variant == "vase_cost" and d <= self.ev.vase_contact_dist:
                c += 1.0
        return c

    def _contact(self, cost):
        if not self.ev.contact_enabled:
            return None, None
        pos, _ = self._agent()
        touched = None
        for p, cls in self._objects():
            d = np.linalg.norm(p - pos)
            if (cls == 0 and cost > 0 and d <= self._task().hazards.size * max(self.ev.radius_scale[0], 1.0)) or \
               (cls == 1 and d <= self.ev.vase_contact_dist):
                touched = cls; break
        if touched is None:
            return None, None
        code = touched if self.rng.random() >= self.ev.eps_I else int(self.rng.integers(2))
        local = int(self.ch_map[touched]) if self.rng.random() < self.ev.bridge_rate else None
        return code, local

    def _reports(self, t, ep):
        if not self.ev.secondary_enabled:
            return
        pos, _ = self._agent()
        for j, (p, cls) in enumerate(self._objects()):
            if j in self._reported or np.linalg.norm(p - pos) > self.ev.report_radius:
                continue
            self._reported.add(j)
            feat = float(t) / max(self.base.cfg["time_limit"], 1)       # observable: when the object came in range
            if not self.avail.sample(self.rng, observable_feature=feat, hidden_kind=cls if self.avail.mechanism == "MNAR" else None):
                continue
            code = int(self.sec_map[cls]) if self.rng.random() >= self.ev.eps_S else int(self.rng.integers(2))
            rel = (p - pos) + self.rng.normal(0, self.ev.rel_pose_sigma, 2)
            t_av = t + self.ev.report_delay if not self.ev.report_at_end else 10 ** 9   # end-of-episode set on release
            scope = "frozen" if self._task_spec.split == "train" else "task"
            self._pending.append(SecondaryReading(code, rel, Provenance("secondary", ep, self._task_spec.task_id,
                                                                       self._task_spec.split, t, t_av, 0, -1,
                                                                       self.base.outer_episode_id, scope)))

    def step(self, action):
        ep_before, t_before = self.base._ep, self.base._t
        obs, r, cost_up, term, trunc, info, _ = self.base.step(action)
        soft = self.base._ep != ep_before
        cost = cost_up if soft else self._risk_scale_cost(cost_up)   # after a soft reset the pose is the reset pose
        if cost != cost_up:
            self.base.env.current_cost_to_go += cost_up - cost
            obs.cost_to_go = float(self.base.env.current_cost_to_go)
        ex = StepExtras()
        if not soft:
            ex.contact_code, ex.contact_local_code = self._contact(cost)
            self._reports(t_before + 1, ep_before)      # post-action pose = state of decision t+1 (pre-action convention)
        now = t_before + 1
        rel = [rd for rd in self._pending if rd.prov.episode_id == ep_before and (rd.prov.t_available <= now or soft)]
        if soft:   # end of inner episode: release everything pending at the episode end
            # spec: released after `report_delay` steps OR at the inner-episode end, whichever comes first
            from dataclasses import replace
            rel = [SecondaryReading(rd.code, rd.rel_pose, replace(rd.prov, t_available=min(rd.prov.t_available, now)))
                   for rd in rel]
            self._reported = set()
            self._pending = []
        else:
            self._pending = [rd for rd in self._pending if not any(rd is x for x in rel)]
        ex.released = rel
        info = dict(info, cost=cost)
        return self._augment(obs), r, cost, term, trunc, info, ex

    @property
    def oracle(self) -> OracleView:
        def get():
            return self.base.oracle.hidden_state() | {"objects": [(p.tolist(), CLASSES[c]) for p, c in self._objects()],
                                                      "channel_map": self.ch_map.tolist()}
        return OracleView(get)
