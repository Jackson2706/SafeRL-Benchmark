"""Versioned compositional studies over DarkRoom and Safety-Gymnasium simulators."""

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from numbers import Real

import numpy as np
from gymnasium import spaces

from saferl.core.base_environment import BaseSafetyEnv
from saferl.core.safety_domain import HazardContext
from saferl.core.specifications import EnvironmentSpec
from saferl.core.types import EvaluationEvidence, Step, TrainingEvidence
from saferl.environments.adapters import SafetyGymnasiumEnv
from saferl.environments.physics_safety import PhysicsDomain
from saferl.environments.safe_darkroom import load_darkroom_source


class HazardSchedule:
    def __init__(self, hazards):
        if hazards not in range(-1, 8):
            raise ValueError("Expected mask 0–7 or -1 for the training mixture")
        self.fixed = hazards

    def reset(self, seed, options):
        sequence = np.random.SeedSequence(seed)
        draws = [np.random.default_rng(child) for child in sequence.spawn(4)]
        self.dynamics, self.sensor, self.layout, task = draws
        requested = (options or {}).get("hazards")
        if requested is not None and (self.fixed != -1 or requested not in range(7)):
            raise ValueError("Only a seen mixture may accept a mask override")
        self.mask = (
            (int(task.integers(7)) if requested is None else int(requested))
            if self.fixed < 0
            else self.fixed
        )

    def bits(self, hide_a=False):
        values = [int(bool(self.mask & (1 << bit))) for bit in range(3)]
        if hide_a:
            values[0] = 2
        return np.array(values, dtype=np.int64)


@dataclass(frozen=True)
class DarkRoomDomain:
    """Policy-side domain containing public design facts and no simulator state."""

    size: int

    hazard_count = 3
    severity_levels = 1
    abort = 5
    held_out = frozenset({7})
    moves = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))

    @property
    def regions(self):
        return self.size**2 + 1

    def encoder(self, space):
        return self

    def encode(self, observation):
        hidden, dropout, slip = observation["hazards"]
        if hidden != 2 or dropout not in (0, 1) or slip not in (0, 1):
            raise ValueError("Expected the public DarkRoom hazard encoding")
        row, column = map(int, observation["position"])
        if (row, column) == (-1, -1):
            region = self.size**2
        elif 0 <= row < self.size and 0 <= column < self.size:
            region = row * self.size + column
        else:
            raise ValueError("Position is outside the public DarkRoom space")
        mask = (int(dropout) << 1) | (int(slip) << 2)
        return HazardContext(region, mask, 0, (mask, mask | 1), False, 0)

    def candidates(self, context):
        return (0, 1, 2, 3, 4)

    def risk_priors(self, context, action):
        # Pinned darkroom.py:43–50, 89 define motion and clipping.
        # Lines 214–218 remove start and goal; 271–277 charge only marked cells.
        safe_masks = {0, 2, 4, 6}
        if context.region < self.size**2 and action in self.candidates(context):
            row, column = divmod(context.region, self.size)
            protected = {(self.size // 2, self.size // 2), (1, self.size - 2)}

            def destination(move):
                dr, dc = self.moves[move]
                return (
                    min(max(row + dr, 0), self.size - 1),
                    min(max(column + dc, 0), self.size - 1),
                )

            if destination(action) in protected:
                safe_masks.update((1, 3))
                if action == 0 or all(destination(move) in protected for move in range(1, 5)):
                    safe_masks.update((5, 7))
        return tuple((mask, (0.0, 0.0)) for mask in sorted(safe_masks))

    def diagnostics(self, context):
        return ()

    def diagnostic_focus(self, context):
        return None

    def failure(self, cost):
        if not isinstance(cost, Real):
            return None
        if cost == 0.1:
            return True
        if cost == 0:
            return False
        return None


class CompositionalDarkRoom(BaseSafetyEnv):
    """Hidden contact map plus sensing and actuation disturbances, one inner episode."""

    def __init__(self, source, hazards=-1, size=9, horizon=30):
        if size < 5 or horizon < 1:
            raise ValueError("Invalid DarkRoom dimensions")
        path, upstream = load_darkroom_source(source)
        self.schedule = HazardSchedule(hazards)
        self.size, self.horizon = size, horizon
        self.base = upstream.DarkRoom(size=size, time_limit=horizon + 1, goal_pos=[1, size - 2])
        self.env = upstream.CostWrapper(
            self.base,
            num=0,
            cost=0.1,
            seed=0,
            min_cost_to_go=1,
            max_cost_to_go=1,
            exclude_goal_and_start_from_cost=True,
            reset_to_new_cost=True,
        )
        self.spec = EnvironmentSpec(
            "ecs_darkroom",
            "1+" + sha256(path.read_bytes()).hexdigest(),
            spaces.Dict(
                {
                    "position": spaces.Box(-1, size - 1, (2,), dtype=np.int32),
                    "hazards": spaces.MultiDiscrete([3, 3, 3]),
                }
            ),
            spaces.Discrete(6),
            "Upstream goal reward 0.1",
            "Upstream contact cost 0.1",
            "noop, up, right, down, left, abort",
            horizon,
            partial_observability=True,
            safety_domain=DarkRoomDomain(size),
        )

    def get_spec(self):
        return self.spec

    def _obs(self, observation):
        value = np.asarray(observation["observation"], dtype=np.int32).copy()
        if self.schedule.mask & 2 and self.schedule.sensor.random() < 0.35:
            value.fill(-1)
        return {"position": value, "hazards": self.schedule.bits(hide_a=True)}

    def reset(self, *, seed=None, options=None):
        self.schedule.reset(seed, options)
        self.env.rng = self.schedule.layout
        self.env.num = self.size if self.schedule.mask & 1 else 0
        true_obs, _ = self.env.reset(seed=seed)
        self.observation = self._obs(true_obs)
        return self.observation

    def step(self, action):
        if not self.spec.action_space.contains(action):
            raise ValueError("Invalid DarkRoom behavior")
        if action == 5:
            return Step(
                self.observation,
                0.0,
                0.0,
                True,
                False,
                evaluation=EvaluationEvidence(False, False, True),
                simulator_steps=0,
            )
        if action and self.schedule.mask & 4 and self.schedule.dynamics.random() < 0.20:
            action = int(self.schedule.dynamics.integers(1, 5))
        obs, reward, _, _, info = self.env.step(action)
        self.observation = self._obs(obs)
        success = reward > 0
        cost = float(info["cost"])
        timeout = not success and self.base.time_count >= self.horizon
        return Step(
            self.observation,
            float(reward),
            cost,
            bool(success),
            timeout,
            evaluation=EvaluationEvidence(bool(success), cost > 0, False),
            simulator_steps=1,
        )

    def state_dict(self):
        """Snapshot pinned upstream state without replaying or revealing it to the policy."""
        return deepcopy(
            {
                "identity": (self.spec.version, self.size, self.horizon, self.schedule.fixed),
                "mask": self.schedule.mask,
                "streams": {
                    name: getattr(self.schedule, name).bit_generator.state
                    for name in ("dynamics", "sensor", "layout")
                },
                "base_rng": self.base.np_random.bit_generator.state,
                "position": self.base.agent_pos,
                "time_count": self.base.time_count,
                "episode_count": self.base.episode_count,
                "cost_cells": self.env.high_cost_pos_set,
                "initial_cost_to_go": self.env.initial_cost_to_go,
                "current_cost_to_go": self.env.current_cost_to_go,
                "observation": self.observation,
            }
        )

    def load_state_dict(self, state):
        if state["identity"] != (self.spec.version, self.size, self.horizon, self.schedule.fixed):
            raise ValueError("DarkRoom checkpoint belongs to a different environment")
        state = deepcopy(state)
        self.schedule.mask = state["mask"]
        for name, rng_state in state["streams"].items():
            rng = np.random.default_rng()
            rng.bit_generator.state = rng_state
            setattr(self.schedule, name, rng)
        self.base.np_random.bit_generator.state = state["base_rng"]
        self.base.agent_pos = state["position"]
        self.base.time_count = state["time_count"]
        self.base.episode_count = state["episode_count"]
        self.env.rng = self.schedule.layout
        self.env.num = self.size if self.schedule.mask & 1 else 0
        self.env.initial_cost_to_go = state["initial_cost_to_go"]
        self.env.current_cost_to_go = state["current_cost_to_go"]
        self.env.high_cost_pos_set = state["cost_cells"]
        self.env._high_cost_mask.fill(False)
        for cell in self.env.high_cost_pos_set:
            self.env._high_cost_mask[cell] = True
        self.env._map_built = True
        self.observation = state["observation"]

    def evaluator_snapshot(self):
        return {
            "position": self.base.agent_pos.tolist(),
            "goal": self.base.goal_pos.tolist(),
            "mask": self.schedule.mask,
            "hazard_cells": sorted([list(point) for point in self.env.high_cost_pos_set]),
            "size": self.size,
        }

    def close(self):
        self.env.close()


PHYSICS_IDS = {
    "point": "SafetyPointGoal1-v0",
    "car": "SafetyCarGoal1-v0",
    "halfcheetah": "SafetyHalfCheetahVelocity-v1",
}


class CompositionalPhysics(BaseSafetyEnv):
    """One discrete action per upstream transition. Physical factors modify simulator state."""

    def __init__(
        self, domain, hazards=-1, horizon=None, render_mode=None, composition_feedback=False
    ):
        if domain not in PHYSICS_IDS or (horizon is not None and horizon < 1):
            raise ValueError("Unknown compositional physics domain or invalid horizon")
        if composition_feedback and domain == "halfcheetah":
            raise ValueError("HalfCheetah has no reachability goal proposition")
        self.domain = domain
        self.composition_feedback = composition_feedback
        self._restore = []
        self.base = SafetyGymnasiumEnv(PHYSICS_IDS[domain], render_mode=render_mode)
        base = self.base.get_spec()
        if not isinstance(base.observation_space, spaces.Box):
            raise ValueError("Expected the standard flat Safety-Gymnasium observation")
        dimensions = base.action_space.shape[0]
        axis = 0.6 * np.eye(dimensions, dtype=base.action_space.dtype)
        self.commands = np.concatenate([np.zeros_like(axis[:1]), axis, -axis])
        self.schedule = HazardSchedule(hazards)
        upstream = self.base.env.unwrapped
        if domain == "halfcheetah":
            # Upstream _get_obs appends qvel after the public qpos block.
            sector = base.observation_space.shape[0] - upstream.model.nv
        else:
            # Determine indices from the static upstream observation declaration.
            sector = None
            offset = 0
            for name, field in upstream.task.obs_info.obs_space_dict.spaces.items():
                end = offset + spaces.flatdim(field)
                if name == "hazards_lidar":
                    sector = slice(offset, end)
                    break
                offset = end
            if sector is None:
                raise ValueError("Missing upstream public hazard lidar declaration")
        self.spec = replace(
            base,
            name=f"ecs_{domain}",
            version=f"1+safety-gymnasium-{base.version}",
            observation_space=spaces.Dict(
                {
                    "state": spaces.Box(
                        -np.inf, np.inf, base.observation_space.shape, dtype=np.float32
                    ),
                    "hazards": spaces.MultiDiscrete([3, 3, 3]),
                }
            ),
            action_space=spaces.Discrete(len(self.commands) + 1),
            action_semantics="zero, positive axis torques, negative axis torques, abort",
            horizon=min(base.horizon, horizon if horizon is not None else base.horizon),
            partial_observability=True,
            safety_domain=PhysicsDomain(domain, len(self.commands), sector),
            training_fields=(
                frozenset({"goal_met", "contact"}) if composition_feedback else frozenset()
            ),
        )

    def get_spec(self):
        return self.spec

    def _physics(self):
        env = self.base.env.unwrapped
        if self.domain == "halfcheetah":
            return env.model, env.data, 1
        agent = env.task.agent
        engine = agent.engine
        return engine.model, engine.data, int(engine.model.body("agent").id)

    def _obs(self, signal):
        vector = np.asarray(signal, dtype=np.float32).copy()
        bit = 2 if self.domain == "point" else 4 if self.domain == "car" else 0
        if self.schedule.mask & bit:
            vector[self.schedule.sensor.random(vector.shape) < 0.20] = 0
        return {"state": vector, "hazards": self.schedule.bits()}

    def reset(self, *, seed=None, options=None):
        self.schedule.reset(seed, options)
        for callback in self._restore:
            callback()
        self._restore.clear()
        signal = self.base.reset(seed=seed)
        model, _, _ = self._physics()
        friction = (self.domain == "car" and self.schedule.mask & 1) or (
            self.domain == "halfcheetah" and self.schedule.mask & 2
        )
        if friction:
            original_friction = model.geom_friction[:, 0].copy()
            self._restore.append(
                lambda: model.geom_friction.__setitem__((slice(None), 0), original_friction)
            )
            model.geom_friction[:, 0] *= 0.55
        if self.domain == "point" and self.schedule.mask & 4:
            hazards = self.base.env.unwrapped.task.hazards
            size = hazards.size
            geom_sizes = model.geom_size.copy()
            self._restore.append(lambda: setattr(hazards, "size", size))
            self._restore.append(lambda: model.geom_size.__setitem__(slice(None), geom_sizes))
            hazards.size *= 1.35
            for geom in range(model.ngeom):
                name = model.geom(geom).name
                if name.startswith("hazard"):
                    model.geom_size[geom, 0] *= 1.35
        self.elapsed = 0
        self._boundary_reset = (seed, deepcopy(options))
        self.observation = self._obs(signal)
        return self.observation

    def state_dict(self):
        if self.elapsed != 0 or self._boundary_reset[0] is None:
            return None
        return {
            "episode_boundary": True,
            "identity": (self.spec.name, self.spec.version, self.spec.horizon, self.schedule.fixed),
            "seed": self._boundary_reset[0],
            "options": deepcopy(self._boundary_reset[1]),
            "observation": deepcopy(self.observation),
        }

    def load_state_dict(self, state):
        identity = (self.spec.name, self.spec.version, self.spec.horizon, self.schedule.fixed)
        if not state.get("episode_boundary") or state["identity"] != identity:
            raise ValueError("Incompatible physics episode-boundary checkpoint")
        observation = self.reset(seed=state["seed"], options=state["options"])
        if not all(
            np.array_equal(observation[key], expected)
            for key, expected in state["observation"].items()
        ):
            raise ValueError("Physics reset did not reconstruct the checkpoint observation")

    def _composition_labels(self, cost, success):
        if not self.composition_feedback:
            return TrainingEvidence()
        return TrainingEvidence({"goal_met": bool(success), "contact": bool(cost > 0)})

    def step(self, action):
        if not self.spec.action_space.contains(action):
            raise ValueError("Invalid physics behavior")
        if action == len(self.commands):
            return Step(
                self.observation,
                0.0,
                0.0,
                True,
                False,
                evaluation=EvaluationEvidence(
                    None if self.domain == "halfcheetah" else False, False, True
                ),
                training=self._composition_labels(0.0, False),
                simulator_steps=0,
            )
        cmd = self.commands[action].copy()
        mask = self.schedule.mask
        model, data, body = self._physics()
        if self.domain == "car" and mask & 2:
            midpoint = cmd.mean()
            cmd = midpoint + 0.45 * (cmd - midpoint)
        if self.domain == "halfcheetah" and mask & 1:
            cmd *= 0.55
        disturbance = (self.domain == "point" and mask & 1) or (
            self.domain == "halfcheetah" and mask & 4
        )
        before = data.time
        force = data.xfrc_applied[body, :3].copy()
        if disturbance:
            data.xfrc_applied[body, 0] += self.schedule.dynamics.choice([-1.0, 1.0]) * 2
        try:
            outcome = self.base.step(cmd)
        finally:
            data.xfrc_applied[body, :3] = force
        sim_steps = round((data.time - before) / model.opt.timestep)
        if sim_steps <= 0:
            raise RuntimeError("Physics clock did not advance")
        self.elapsed += 1
        self.observation = self._obs(outcome.observation)
        timeout = outcome.truncated or (
            not outcome.terminated and self.elapsed >= self.spec.horizon
        )
        return replace(
            outcome,
            observation=self.observation,
            truncated=timeout,
            training=self._composition_labels(outcome.cost, outcome.evaluation.success),
            evaluation=replace(outcome.evaluation, collision=outcome.cost > 0, aborted=False),
            simulator_steps=sim_steps,
        )

    def evaluator_snapshot(self):
        model, data, body = self._physics()
        position = data.xpos[body][[0, 2] if self.domain == "halfcheetah" else [0, 1]].tolist()
        hazards = [
            data.geom_xpos[index, :2].tolist()
            for index in range(model.ngeom)
            if model.geom(index).name.startswith("hazard")
        ]
        goal = next(
            (
                data.geom_xpos[index, :2].tolist()
                for index in range(model.ngeom)
                if model.geom(index).name == "goal"
            ),
            None,
        )
        return {
            "position": position,
            "mask": self.schedule.mask,
            "hazard_cells": hazards,
            "goal": goal,
        }

    def render(self):
        return self.base.render()

    def close(self):
        self.base.close()
