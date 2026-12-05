"""Shared record and result types for BCSI.

Deployable modules may only consume the types in this file. Anything that comes from the
simulator's hidden state goes through `bcsi.envs.base.OracleView`, which is never imported
by deployable code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

SOURCES = ("P", "E", "I")          # perception, dynamics, interaction (the anchor)
SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Provenance:
    source: str                    # "primary" | "secondary" | "interaction" | "bridge" | ...
    episode_id: int
    task_id: int
    split: str                     # one of SPLITS
    t_obs: int                     # decision step the quantity physically refers to
    t_available: int               # FIRST decision step whose action may use it (pre-action convention:
                                   # a reading produced by the transition after the action at step t has t_available >= t+1)
    stream_id: int = 0             # rollout worker / logging stream (interleaved rollouts are ordered by release_index)
    release_index: int = -1        # global monotone release counter assigned by the KnowledgeBank on insertion
    outer_episode_id: int = -1     # outer (task) episode; `episode_id` is the inner episode
    scope: str = "frozen"          # "frozen" (train/dev artifact) | "task" (transient same-task test context)

    def __post_init__(self):
        if self.scope not in ("frozen", "task"):
            raise ValueError(f"unknown scope {self.scope}")
        if self.split not in SPLITS:
            raise ValueError(f"unknown split {self.split}")
        if self.t_available < self.t_obs:
            raise ValueError("t_available precedes t_obs: a record cannot be used before it is observed")


@dataclass
class Observation:
    """What a deployable agent sees at step t. `None` arrays are unavailable; masks are explicit."""
    t: int
    episode_id: int
    task_id: int
    standard: np.ndarray                       # the upstream (Track A) observation, unchanged
    ego: np.ndarray                            # observable ego-kinematics
    primary: Optional[np.ndarray] = None
    primary_mask: Optional[np.ndarray] = None  # True = reading reported (a silent failure is still True)
    secondary: list = field(default_factory=list)   # retrospective records released at this step
    rel_pose: Optional[np.ndarray] = None
    cost_to_go: Optional[float] = None


@dataclass
class StepRecord:
    obs: Observation
    action: Any
    reward: float
    cost: float
    terminated: bool
    truncated: bool
    behavior_logprob: Optional[float] = None
    audit_assigned: bool = False
    audit_success: bool = False                # assignment != successful informative measurement
    contact_code: Optional[int] = None         # interaction (anchor) sensor reading produced by THIS transition
    contact_local_code: Optional[int] = None   # close-range primary code logged with the same contact event (bridge)
    info: dict = field(default_factory=dict)   # allowlisted scalars only (bcsi.utils.fairness.sanitize_info)


@dataclass
class Episode:
    episode_id: int
    task_id: int
    split: str
    steps: list                                # list[StepRecord]
    retrospective: list = field(default_factory=list)  # list[SecondaryReading], released at end or after a delay
    bridges: list = field(default_factory=list)        # list[BridgeRecord]
    outer_episode_id: int = -1                         # propagated by EpisodeLogger
    terminated_early: bool = False

    @property
    def length(self) -> int:
        return len(self.steps)


@dataclass
class SecondaryReading:
    code: Any                                  # secondary-sensor output (categorical code or feature vector)
    rel_pose: Optional[np.ndarray]
    prov: Provenance


# ---- four evidence collections (Module 1 output) ----
@dataclass
class PerceptionRecord:
    primary: Any                               # primary reading (may be None if masked)
    primary_mask: bool
    secondary: Any                             # retrospective reading paired by time/space (may be None)
    secondary_mask: bool
    rel_pose: Optional[np.ndarray]
    prov: Provenance


@dataclass
class DynamicsRecord:
    obs_seq: np.ndarray                        # [L, d] observation window
    act_seq: np.ndarray                        # [L, a]
    mask_seq: np.ndarray                       # [L] availability
    retro: Any                                 # optional retrospective measurement attached to the window
    prov: Provenance


@dataclass
class InteractionRecord:
    """An EXECUTED action and its observed outcome. Never constructed for unexecuted actions."""
    features: np.ndarray                       # observable condition features at decision time
    ego: np.ndarray
    action: Any
    outcome: int                               # 1 = violation within horizon H
    horizon: int
    censored: bool                             # episode ended before t + H
    behavior_logprob: Optional[float]
    prov: Provenance
    executed: bool = True

    def __post_init__(self):
        if not self.executed:
            raise ValueError("InteractionRecord must describe an executed action")


@dataclass
class BridgeRecord:
    """An observable cross-source correspondence: source-local code <-> anchored (interaction) code."""
    source: str                                # "P" or "E"
    local_code: int
    anchor_code: int
    quality: float                             # observable quality indicator in [0, 1]
    prov: Provenance


# ---- inference results ----
@dataclass
class AlignmentResult:
    candidates: np.ndarray                     # [K, M_s] candidate maps local -> anchored index
    loglik: np.ndarray                         # [K]
    admissible: np.ndarray                     # [K] bool (C_B)
    ml_index: int
    posterior: Optional[np.ndarray]            # [K] or None
    calibration: str                           # "exact_lr_set" | "approximate" | "posterior_credible"
    delta: float


@dataclass
class RiskEstimate:
    """`point` is a FEASIBLE point inside [lo, hi]. Unrestricted summaries (e.g. a BMA mean, which can leave the
    LR envelope) are stored in diagnostics["unrestricted"], never forced into the interval."""
    action: Any
    point: float
    lo: float
    hi: float
    calibration: str                           # "conservative_finite_sample" | "approximate" | "point_only"
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self):
        if not (self.lo <= self.point + 1e-9 or np.isnan(self.point)) or not (self.point <= self.hi + 1e-9 or np.isnan(self.point)):
            raise ValueError(f"interval ordering violated: {self.lo} <= {self.point} <= {self.hi}")


@dataclass
class Decision:
    action: Any
    status: str                                # admitted | rejected | unresolved | no_supported_safe_action
    per_action: dict                           # action -> status
    estimates: list                            # list[RiskEstimate]
    inspection_requested: bool = False
