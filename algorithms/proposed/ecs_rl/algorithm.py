import random
from dataclasses import dataclass, field, replace
from time import perf_counter

import torch
from gymnasium import spaces

from saferl.algorithms.off_policy.dqn import DQN
from saferl.algorithms.off_policy.replay import ReplayConfig
from saferl.algorithms.proposed.ecs_rl.acquisition import select_probe
from saferl.algorithms.proposed.ecs_rl.compositional_inference import (
    InteractionConstraint,
    risk_bounds,
)
from saferl.algorithms.proposed.ecs_rl.decision import certification_gap, classify, spend
from saferl.algorithms.proposed.ecs_rl.knowledge_bank import (
    EvidenceKey,
    EvidenceRecord,
    KnowledgeBank,
)
from saferl.algorithms.proposed.ecs_rl.retrieval import retrieve
from saferl.core.adaptation import AdaptationUpdate
from saferl.core.base_algorithm import TaskAlgorithm
from saferl.core.capabilities import Capabilities
from saferl.core.safety_domain import SafetyDomain


@dataclass
class ECSConfig(ReplayConfig):
    delta: float = 0.1
    alpha: float = 0.05
    exploration_risk: float = 0.01
    probe_allowance: int = 2
    acquisition_penalty: float = 0.002
    acquisition: str = "gap"
    inference: str = "unrestricted"
    interaction_bound: float = 0.2
    assumption_source: str = ""
    evidence_unit: str = "step"


@dataclass(frozen=True)
class ECSState:
    remaining: float
    probes: float
    task_adaptation: bool = False
    measurements: dict = field(default_factory=dict)
    local_trials: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)
    episode_evidence: frozenset = frozenset()


class ECSRL(DQN, TaskAlgorithm):
    """One-step risk certificates over DQN task values."""

    replay_config = ECSConfig
    solve_bounds = staticmethod(risk_bounds)
    capabilities = Capabilities(
        (spaces.Discrete,),
        frozenset({"off_policy", "finite_risk_inference"}),
        task_aware=True,
        cross_episode_context=True,
        online_pretraining=True,
        frozen_adaptation=True,
        shielding=True,
        requires_safety_domain=True,
    )

    def setup(self, env_spec, config):
        self.domain: SafetyDomain = env_spec.safety_domain
        if self.domain is None:
            raise ValueError("ECS-RL requires a declared compositional safety domain")
        super().setup(env_spec, config)
        cfg = self.config
        if not all(0 < value < 1 for value in (cfg.delta, cfg.alpha)) or not (
            0 <= cfg.exploration_risk <= 1
            and cfg.probe_allowance >= 0
            and cfg.acquisition_penalty >= 0
        ):
            raise ValueError("Invalid ECS-RL risk, confidence or acquisition allowances")
        if cfg.evidence_unit not in ("step", "episode"):
            raise ValueError("Evidence unit must be step or episode")
        if cfg.acquisition not in ("gap", "off", "width", "random"):
            raise ValueError("Unknown acquisition objective")
        if cfg.inference not in ("unrestricted", "bounded", "additive", "point", "direct"):
            raise ValueError("Unknown ECS-RL inference mode")
        if cfg.inference in ("bounded", "additive") and not cfg.assumption_source:
            raise ValueError("Structural constraints require a declared assumption source")
        if cfg.interaction_bound < 0:
            raise ValueError("Expected a nonnegative interaction bound")
        self.encoder = self.domain.encoder(env_spec.observation_space)
        self.cells = 1 << self.domain.hazard_count
        if not 2 <= self.cells <= 1024 or not env_spec.action_space.contains(self.domain.abort):
            raise ValueError("Invalid compositional domain lattice or abort action")
        capacity = (
            self.cells * self.domain.regions * self.domain.severity_levels * env_spec.action_space.n
        )
        self.bank = KnowledgeBank(cfg.alpha / 2, capacity, f"{env_spec.name}:{env_spec.version}")
        self.training_state = self.reset_state()
        self.counts = {"probes": 0, "probe_failures": 0, "aborts": 0, "cumulative_reward": 0.0}

    def reset_state(self):
        return ECSState(self.config.delta, self.config.probe_allowance)

    def begin_task(self, context):
        return replace(self.reset_state(), task_adaptation=True)

    def begin_episode(self, observation, state):
        return replace(state, remaining=self.config.delta, episode_evidence=frozenset())

    def end_episode(self, state):
        return AdaptationUpdate(state)

    def on_environment_reset(self):
        self.training_state = self.reset_state()

    def _applicable(self, records, context, action):
        for key, value in records.items():
            region, severity, mask, *target = key
            # Older corridor checkpoints stored the only diagnostic target implicitly.
            behavior = target[0] if target else self.domain.diagnostic_focus(context)
            if (region, severity, behavior) == (context.region, context.severity, action):
                yield mask, value

    def _interval(self, context, action, state, hypothetical=None):
        cfg = self.config
        evidence = retrieve(
            context,
            action,
            self.bank,
            point=cfg.inference == "point",
            hazard_count=self.domain.hazard_count,
        )
        constraints = self.domain.risk_priors(context, action)
        measured = [
            (mask, value) for mask, value in self._applicable(state.measurements, context, action)
        ]
        measured.extend(
            (mask, EvidenceRecord(*counts).bounds(cfg.alpha / 2, self.bank.capacity))
            for mask, counts in self._applicable(state.local_trials, context, action)
        )
        if hypothetical is not None and len(context.plausible) == 1:
            measured.append((context.plausible[0], hypothetical))
        structure = ()
        if cfg.inference == "bounded":
            structure = (
                InteractionConstraint(
                    self.cells - 1, 0, cfg.interaction_bound, cfg.assumption_source
                ),
            )
        elif cfg.inference == "additive":
            structure = tuple(
                InteractionConstraint(mask, 0, 0, cfg.assumption_source)
                for mask in range(self.cells)
                if mask.bit_count() > 1
            )
        intervals = evidence.intervals
        if cfg.inference == "direct":
            intervals = {
                mask: interval for mask, interval in intervals.items() if mask in context.plausible
            }
        return self.solve_bounds(
            intervals,
            context.plausible,
            structure,
            (*constraints, *measured),
            hazard_count=self.domain.hazard_count,
        )

    @torch.no_grad()
    def _choose(self, observation, state, deterministic, *, epsilon=0.0, training=False):
        started = perf_counter()
        ctx = self.encoder.encode(observation)
        if training and self.domain.held_out.intersection(ctx.plausible):
            # An ambiguous policy observation may legitimately include ABC.
            # Reject an exact held-out mask, without exposing the true mask.
            if len(ctx.plausible) == 1:
                raise ValueError("Configuration belongs to the held-out evaluation split")
        scores = self.q(self.observations.batch([observation]))[0].tolist()
        values = {action: scores[action] for action in self.domain.candidates(ctx)}
        bounds = {action: self._interval(ctx, action, state) for action in values}
        focus = self.domain.diagnostic_focus(ctx)
        decision = classify(values, bounds, state.remaining)
        best = decision.best
        probe = None
        library = ()
        if (
            len(ctx.plausible) == 1
            and self.config.acquisition != "off"
            and (training or state.task_adaptation)
        ):
            library = tuple(
                item
                for item in self.domain.diagnostics(ctx)
                if item.target in bounds
                and bounds[item.target].status == "ok"
                and not any(
                    mask == ctx.plausible[0]
                    for mask, _ in self._applicable(state.measurements, ctx, item.target)
                )
            )
            probe = select_probe(
                library,
                values,
                bounds,
                state.remaining,
                self.config.exploration_risk,
                state.probes,
                lambda action, interval: self._interval(ctx, action, state, interval),
                penalty=self.config.acquisition_penalty,
                objective=self.config.acquisition,
            )
        if probe is not None:
            action = probe
            chosen = next(item for item in library if item.behavior == action)
            upper, probe_cost = chosen.risk.upper, chosen.cost
        elif best is None:
            action, upper = self.domain.abort, 0.0
        else:
            action = (
                random.choice(decision.safe)
                if not deterministic and len(decision.safe) > 1 and random.random() < epsilon
                else best
            )
            upper = bounds[action].upper
        if probe is None:
            probe_cost = 0
        report = {
            "bounds": {
                candidate: (bound.lower, bound.upper, bound.status)
                for candidate, bound in bounds.items()
            },
            "gate_action": focus,
            "safe": decision.safe,
            "unsafe": decision.unsafe,
            "unresolved": decision.unresolved,
            "gap": certification_gap(values, bounds, state.remaining),
            "best_certified_value": values[best] if best is not None else None,
            "threshold": state.remaining,
            "probe_action": probe is not None,
            "infeasible": best is None,
            "knowledge_records": len(self.bank.records) + len(state.local_trials),
            "supported_configurations": len(
                retrieve(ctx, focus, self.bank, hazard_count=self.domain.hazard_count).observed
            )
            if focus is not None
            else 0,
            "chosen_action": action,
            "chosen_upper": upper,
            "remaining_after": spend(state.remaining, upper),
            "inference_ms": 1e3 * (perf_counter() - started),
        }
        return action, replace(
            state,
            remaining=spend(state.remaining, upper),
            probes=state.probes - probe_cost,
            report=report,
        )

    def act(self, observation, state, deterministic):
        return self._choose(
            observation, state or self.reset_state(), deterministic, epsilon=self.config.epsilon_end
        )

    def decision_diagnostics(self, state):
        return state.report

    def _measure(self, observation, action, next_observation, state):
        if next_observation is None:
            return state
        ctx, after = self.encoder.encode(observation), self.encoder.encode(next_observation)
        assay = next(
            (item for item in self.domain.diagnostics(ctx) if item.behavior == action), None
        )
        if assay is None:
            return state
        readings = {code: bounds for code, bounds, _ in assay.outcomes}
        if (
            len(ctx.plausible) != 1
            or after.diagnostic not in readings
            or (after.region, after.severity, after.plausible)
            != (ctx.region, ctx.severity, ctx.plausible)
        ):
            return state
        key = (ctx.region, ctx.severity, ctx.plausible[0], assay.target)
        return replace(state, measurements=state.measurements | {key: readings[after.diagnostic]})

    def _reserve_trial(self, state, key):
        """Use the first eligible visit per key and episode in episode mode.

        Inclusion is decided before reading that visit's outcome. This removes
        duplicated within-episode layouts, while the evidence protocol must
        still justify comparability across episodes for each key.
        """
        if self.config.evidence_unit == "step":
            return state, True
        if key in state.episode_evidence:
            return state, False
        return replace(state, episode_evidence=state.episode_evidence | {key}), True

    def observe(self, feedback, state):
        context = self.encoder.encode(feedback.observation)
        if feedback.action in self.domain.candidates(context) and len(context.plausible) == 1:
            key = (context.region, context.severity, context.plausible[0], feedback.action)
            state, include = self._reserve_trial(state, key)
            if include:
                observations, failures, censored = state.local_trials.get(key, (0, 0, 0))
                failure = self.domain.failure(feedback.cost)
                state = replace(
                    state,
                    local_trials=state.local_trials
                    | {
                        key: (
                            observations + 1,
                            failures + int(failure is True),
                            censored + int(failure is None),
                        )
                    },
                )
        return self._measure(
            feedback.observation, feedback.action, feedback.next_observation, state
        )

    def train_until(self, runtime, target_step):
        cfg = self.config
        while runtime.step_count < target_step:
            obs = runtime.observation()
            step = runtime.step_count
            fraction = min(step / cfg.epsilon_steps, 1)
            epsilon = (
                1.0
                if step < cfg.warmup
                else cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)
            )
            action, state = self._choose(
                obs, self.training_state, False, epsilon=epsilon, training=True
            )
            outcome = runtime.collect(action)
            context = self.encoder.encode(obs)
            if len(context.plausible) == 1:
                key = EvidenceKey(
                    context.plausible[0],
                    context.region,
                    action,
                    self.bank.source,
                    severity=context.severity,
                )
                state, include = self._reserve_trial(state, key)
                if include:
                    failure = self.domain.failure(outcome.cost)
                    self.bank.record(key, ("runtime", runtime.step_count), failure)
            self.counts["cumulative_reward"] += outcome.reward
            probed = state.report["probe_action"]
            self.counts["probes"] += probed
            self.counts["probe_failures"] += probed and self.domain.failure(outcome.cost) is True
            self.counts["aborts"] += state.report["infeasible"]
            state = self._measure(obs, action, outcome.next_observation, state)
            self.training_state = (
                self.reset_state() if outcome.terminated or outcome.truncated else state
            )
            self.buffer.append(outcome)
            if (
                runtime.step_count >= cfg.warmup
                and len(self.buffer) >= cfg.batch_size
                and runtime.step_count % cfg.update_interval == 0
            ):
                self.update(runtime, self.batch(), runtime.step_count)

    def training_diagnostics(self):
        return {**self.counts, "knowledge_records": len(self.bank.records)}

    def state_dict(self):
        return {
            **super().state_dict(),
            "bank": self.bank.state_dict(),
            "training_state": self.training_state,
            "counts": self.counts.copy(),
        }

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.bank.load_state_dict(state["bank"])
        self.training_state = state["training_state"]
        self.counts = state["counts"].copy()
