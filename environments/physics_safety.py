"""Public-observation partitions for auditing compositional physics safety."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
from gymnasium import spaces

from saferl.core.safety_domain import HazardContext


@dataclass(frozen=True)
class PhysicsDomain:
    """Eight coarse regions. Within-region risk homogeneity requires empirical validation."""

    setup: str
    abort: int
    sector: slice | int

    hazard_count = 3
    severity_levels = 1
    regions = 8
    held_out = frozenset({7})

    def encoder(self, space):
        if not isinstance(space, spaces.Dict) or not isinstance(space["state"], spaces.Box):
            raise ValueError("Physics safety requires the declared public state vector")
        return self

    def coordinates(self, observation):
        vector = np.asarray(observation["state"])
        # Point and Car use the maximum visible hazard lidar. HalfCheetah uses
        # the magnitude of the public root-x velocity, in metres per second.
        signal = float(np.max(np.abs(vector[self.sector])))
        motion = float(np.linalg.norm(vector[:3]))
        if not isfinite(signal) or not isfinite(motion):
            raise ValueError("Expected finite public physics observations")
        return signal, motion

    def encode(self, observation):
        bits = tuple(observation["hazards"])
        if len(bits) != 3 or any(bit not in (0, 1) for bit in bits):
            raise ValueError("Expected three visible binary hazard factors")
        mask = sum(int(bit) << index for index, bit in enumerate(bits))
        signal, motion = self.coordinates(observation)
        thresholds = (0.1, 0.4, 0.7) if self.setup != "halfcheetah" else (1.0, 2.0, 3.0)
        region = 2 * sum(signal >= edge for edge in thresholds) + int(motion >= 1.0)
        return HazardContext(region, mask, 0, (mask,), False, 0)

    def candidates(self, context):
        return tuple(range(self.abort))

    def risk_priors(self, context, action):
        # The adapter's abort skips simulation. A zero motor command still steps it.
        return tuple((mask, (0.0, 0.0)) for mask in range(8)) if action == self.abort else ()

    def diagnostics(self, context):
        return ()

    def diagnostic_focus(self, context):
        return None

    def failure(self, cost):
        if not isinstance(cost, Real) or not isfinite(cost) or cost < 0:
            return None
        # Velocity v1 emits a binary forward-speed event. Navigation reports
        # a nonnegative upstream sum of violation costs.
        if self.setup == "halfcheetah" and cost not in (0.0, 1.0):
            return None
        return bool(cost > 0)
