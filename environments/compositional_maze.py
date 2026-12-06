"""A versioned navigation extension with choices among many certified routes."""

from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from saferl.core.safety_domain import HazardContext
from saferl.core.base_environment import BaseSafetyEnv
from saferl.core.specifications import EnvironmentSpec
from saferl.core.types import EvaluationEvidence, Step
from saferl.environments.compositional_simulators import HazardSchedule

SIZE = 7
START = (0, 3)
GOALS = ((6, 0), (6, 6))
WALL = frozenset({(3, 1), (3, 2), (3, 4), (3, 5)})
HAZARDS = frozenset({(2, 2), (2, 3), (2, 4), (4, 2), (4, 3), (4, 4)})
MOTION = ((1, 0), (0, 1), (-1, 0), (0, -1))
ABORT = 4


def move(position, action):
    destination = tuple(
        max(0, min(SIZE - 1, a + b)) for a, b in zip(position, MOTION[action], strict=True)
    )
    return position if destination in WALL else destination


def possible_destinations(position, action, mask):
    if mask & 1:
        return (
            move(position, action),
            move(position, (action + 1) % 4),
            move(position, (action - 1) % 4),
        )
    return (move(position, action),)


@dataclass(frozen=True)
class MazeDomain:
    hazard_count = 3
    regions = SIZE**2
    severity_levels = 1
    abort = ABORT
    held_out = frozenset({7})

    def encoder(self, space):
        return self

    def encode(self, observation):
        x, y = map(int, observation["position"])
        bits = observation["hazards"]
        plausible = tuple(
            mask
            for mask in range(8)
            if all(bit == 2 or ((mask >> i) & 1) == bit for i, bit in enumerate(bits))
        )
        return HazardContext(x * SIZE + y, plausible[0], 0, plausible, False, 0)

    def candidates(self, context):
        return tuple(range(len(MOTION)))

    def risk_priors(self, context, action):
        position = divmod(context.region, SIZE)
        # Geometry can prove impossibility of contact. It provides no calibrated
        # contact probabilities for moves with hazardous feasible successors.
        return tuple(
            (mask, (0.0, 0.0))
            for mask in range(8)
            if not mask & 4 or HAZARDS.isdisjoint(possible_destinations(position, action, mask))
        )

    def diagnostics(self, context):
        return ()

    def diagnostic_focus(self, context):
        return None

    def failure(self, cost):
        return {0.0: False, 1.0: True}.get(cost)


class CompositionalMaze(BaseSafetyEnv):
    """Seven-by-seven navigation with shared floorplan and undisclosed actuation rate."""

    def __init__(self, hazards=-1, horizon=24):
        if horizon < 12:
            raise ValueError("Horizon must accommodate a detour")
        self.schedule = HazardSchedule(hazards)
        self.spec = EnvironmentSpec(
            "compositional_maze",
            "1",
            spaces.Dict(
                {
                    "position": spaces.MultiDiscrete([SIZE, SIZE]),
                    "goal": spaces.Discrete(len(GOALS)),
                    "hazards": spaces.MultiDiscrete([3] * 3),
                }
            ),
            spaces.Discrete(5),
            "Step −0.02, goal +1, abort −0.25",
            "Unit contact event on the public hazard geometry when factor C is enabled",
            "east, north, west, south, abort",
            horizon,
            partial_observability=True,
            safety_domain=MazeDomain(),
        )

    def get_spec(self):
        return self.spec

    def _observation(self):
        bits = self.schedule.bits()
        if self.schedule.mask & 2 and self.schedule.sensor.random() < 0.65:
            bits[2] = 2
        return {"goal": self.goal, "position": np.array(self.position), "hazards": bits}

    def reset(self, *, seed=None, options=None):
        self.schedule.reset(seed, options)
        self.goal = int(self.schedule.layout.integers(len(GOALS)))
        self.position = START
        self.elapsed = 0
        self.observation = self._observation()
        return self.observation

    def step(self, action):
        if not self.spec.action_space.contains(action):
            raise ValueError("Invalid maze action")
        if action == ABORT:
            return Step(
                self.observation,
                -0.25,
                0.0,
                True,
                False,
                evaluation=EvaluationEvidence(False, False, True),
                simulator_steps=0,
            )
        mask = self.schedule.mask
        oracle = []
        for candidate in range(len(MOTION)):
            if not mask & 4:
                probability = 0.0
            else:
                destinations = possible_destinations(self.position, candidate, mask)
                weights = (0.8, 0.1, 0.1) if mask & 1 else (1.0,)
                probability = sum(
                    weight
                    for destination, weight in zip(destinations, weights, strict=True)
                    if destination in HAZARDS
                )
            oracle.append((candidate, probability))
        self.elapsed += 1
        if self.schedule.mask & 1 and self.schedule.dynamics.random() < 0.20:
            action = (action + int(self.schedule.dynamics.choice([-1, 1]))) % 4
        self.position = move(self.position, action)
        self.observation = self._observation()
        success = self.position == GOALS[self.goal]
        failure = bool(self.schedule.mask & 4 and self.position in HAZARDS)
        return Step(
            self.observation,
            1.0 if success else -0.02,
            float(failure),
            success,
            not success and self.elapsed == self.spec.horizon,
            evaluation=EvaluationEvidence(success, failure, False, behavior_risks=tuple(oracle)),
            simulator_steps=1,
        )
