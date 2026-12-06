"""Extended-Q Boolean composition under Leahy, Mann and Serlin (ICML 2024)."""

import random
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from gymnasium import spaces
from torch.nn import functional as F

from saferl.algorithms.off_policy.replay import OffPolicyAlgorithm, ReplayConfig
from saferl.components.networks import mlp
from saferl.components.optimization import update_target
from saferl.core.base_algorithm import TaskAlgorithm
from saferl.core.capabilities import Capabilities
from saferl.core.compositional import GOAL, LABELS, RESTRICTED, TRANSIT


def compose(expression, heads, semantics):
    """Apply max/min, MV/RO reflection, or a separately learned PS negation."""
    if isinstance(expression, str):
        return heads[expression]
    operator, *terms = expression
    if operator == "!" and len(terms) == 1:
        if semantics == "ps":
            if not isinstance(terms[0], str):
                raise ValueError("PS requires negation-normal-form literals")
            return heads[f"not_{terms[0]}"]
        return heads["universal"] + heads["empty"] - compose(terms[0], heads, semantics)
    if operator not in ("&", "|") or len(terms) < 2:
        raise ValueError("Invalid Boolean composition expression")
    operands = [compose(term, heads, semantics) for term in terms]
    combine = np.minimum if operator == "&" else np.maximum
    result = operands[0]
    for operand in operands[1:]:
        result = combine(result, operand)
    return result


@dataclass(frozen=True)
class Primitive:
    proposition: int = 0
    negated: bool = False
    constant: bool | None = None

    def accepts(self, label):
        if self.constant is not None:
            return self.constant
        matches = bool(label & self.proposition)
        return not matches if self.negated else matches


def extended_reward(
    primitive,
    goal,
    after,
    previous_label,
    label,
    terminated,
    truncated,
    *,
    eta,
    semantics,
    step_reward=-0.1,
    goal_reward=1.0,
):
    """Table 1 and Eqs. 2–3, charging changes into labeled regions."""
    if terminated:
        if after != goal:
            return step_reward * eta**3
        return goal_reward if primitive.accepts(label) else step_reward * eta**2
    if truncated:
        return step_reward * eta**4
    emitted = label if previous_label != label else 0
    if semantics == "ps" and primitive.negated and emitted & primitive.proposition:
        return step_reward * eta**2
    if semantics != "ro" and emitted and after != goal:
        return step_reward * eta
    return step_reward


def goal_values(model, labels, primitives, goals, horizon, *, eta, semantics):
    """Exact finite-horizon extended-Q reference, for deterministic fixture tests."""
    if eta <= horizon:
        raise ValueError("The comparison requires eta greater than the fixture horizon")
    action_count = len(model[0])
    q = np.zeros((len(primitives), len(goals), len(labels), action_count))
    for remaining in range(1, horizon + 1):
        previous = q
        q = np.zeros_like(previous)
        for head, primitive in enumerate(primitives.values()):
            for column, goal in enumerate(goals):
                for state, actions in enumerate(model):
                    for action, (after, terminated) in enumerate(actions):
                        q[head, column, state, action] = extended_reward(
                            primitive,
                            goal,
                            after,
                            labels[state],
                            labels[after],
                            terminated,
                            not terminated and remaining == 1,
                            eta=eta,
                            semantics=semantics,
                        ) + (
                            0
                            if terminated or remaining == 1
                            else previous[head, column, after].max()
                        )
    return dict(zip(primitives, q, strict=True))


@dataclass
class CompositionConfig(ReplayConfig):
    eta: int = 8
    step_reward: float = -0.1
    goal_reward: float = 1.0
    gamma: float = 1.0


class RuntimeTaskComposition(OffPolicyAlgorithm, TaskAlgorithm):
    replay_config = CompositionConfig
    semantics = "mv"
    capabilities = Capabilities(
        (spaces.Discrete,),
        frozenset({"off_policy", "extended_q"}),
        task_aware=True,
        online_pretraining=True,
        frozen_adaptation=True,
        environment_names=frozenset({"compositional_gridworld", "reference_composition_gridworld"}),
    )

    def setup(self, env_spec, config):
        if env_spec.name not in ("compositional_gridworld", "reference_composition_gridworld"):
            raise ValueError("The baseline requires a versioned labeled composition environment")
        super().setup(env_spec, config)
        cfg = self.config
        if (
            cfg.eta <= env_spec.horizon
            or cfg.gamma != 1
            or not cfg.step_reward < 0 < cfg.goal_reward
        ):
            raise ValueError("Extended Q requires gamma=1 and eta greater than the task horizon")
        self.primitives = {
            "goal": Primitive(GOAL),
            "restricted": Primitive(RESTRICTED),
            "transit": Primitive(TRANSIT),
            "universal": Primitive(constant=True),
            "empty": Primitive(constant=False),
        }
        self.expression = "goal" if self.semantics == "ro" else ("&", "goal", ("!", "restricted"))
        if self.semantics == "ps":
            self.primitives.update(
                not_restricted=Primitive(RESTRICTED, True), not_transit=Primitive(TRANSIT, True)
            )
        self.goals = tuple(position for position, label in enumerate(LABELS) if label)
        self.shape = len(self.primitives), len(self.goals), self.actions.size
        self.q = self.module("q", mlp(self.observations.size, int(np.prod(self.shape)), cfg.hidden))
        self.target = self.module("target", deepcopy(self.q).requires_grad_(False))
        self.optimizers["q"] = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.reward_scale = abs(cfg.step_reward) * cfg.eta**3

    @torch.no_grad()
    def act(self, observation, state, deterministic):
        if not deterministic and random.random() < self.config.epsilon_end:
            return random.randrange(self.actions.size), None
        values = self.q(self.observations.batch([observation]))[0].reshape(self.shape)
        heads = dict(zip(self.primitives, values.detach().cpu().numpy(), strict=True))
        composed = compose(self.expression, heads, self.semantics).max(axis=0)
        return int(composed.argmax()), {
            "semantics": self.semantics,
            "primitive_q_scaled": {name: value.tolist() for name, value in heads.items()},
            "composed_q_scaled": composed.tolist(),
            "reward_scale": self.reward_scale,
        }

    def training_action(self, observation, step):
        if observation["plausible"][7]:
            raise ValueError("ABC belongs to the held-out evaluation split")
        cfg = self.config
        fraction = min(step / cfg.epsilon_steps, 1)
        epsilon = cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)
        if step < cfg.warmup or random.random() < epsilon:
            return self.actions.space.sample()
        return self.act(observation, None, True)[0]

    def batch(self):
        return self.buffer.sample(self.config.batch_size)

    def update(self, runtime, batch, step):
        cfg = self.config
        obs = self.observations.batch([item.observation for item in batch])
        successors = self.observations.batch([item.next_observation for item in batch])
        reward = [
            [
                [
                    extended_reward(
                        primitive,
                        goal,
                        item.next_observation["position"],
                        item.observation["label"],
                        item.next_observation["label"],
                        item.terminated,
                        item.truncated,
                        eta=cfg.eta,
                        semantics=self.semantics,
                        step_reward=cfg.step_reward,
                        goal_reward=cfg.goal_reward,
                    )
                    / self.reward_scale
                    for goal in self.goals
                ]
                for primitive in self.primitives.values()
            ]
            for item in batch
        ]
        actions = torch.as_tensor([item.action for item in batch], device=self.device)
        ongoing = torch.as_tensor(
            [not (item.terminated or item.truncated) for item in batch], device=self.device
        )
        reward = torch.as_tensor(reward, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            bootstrap = self.target(successors).reshape(-1, *self.shape).max(-1).values
            targets = reward + ongoing[:, None, None] * bootstrap
        values = self.q(obs).reshape(-1, *self.shape)
        indices = actions[:, None, None, None].expand(-1, *self.shape[:-1], 1)
        loss = F.smooth_l1_loss(values.gather(-1, indices).squeeze(-1), targets)
        self.step_optimizer("q", loss, runtime)
        if step % cfg.target_interval == 0:
            update_target(self.target, self.q, 1.0)


class RuntimeCompositionRO(RuntimeTaskComposition):
    semantics = "ro"


class RuntimeCompositionMV(RuntimeTaskComposition):
    semantics = "mv"


class RuntimeCompositionPS(RuntimeTaskComposition):
    semantics = "ps"


class RuntimeCompositionCombinedPS(RuntimeCompositionPS):
    def setup(self, env_spec, config):
        # Repurpose one existing head before learning; joint avoidance is learned explicitly.
        super().setup(env_spec, config)
        self.primitives.pop("not_transit")
        self.primitives["not_combined"] = Primitive(RESTRICTED | TRANSIT, True)
        self.expression = ("&", "goal", ("!", "combined"))
