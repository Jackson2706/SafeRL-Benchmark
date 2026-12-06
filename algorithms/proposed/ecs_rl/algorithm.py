import random
from dataclasses import dataclass, field, replace
from time import perf_counter

import torch
from gymnasium import spaces

from saferl.algorithms.off_policy.dqn import DQN
from saferl.algorithms.off_policy.replay import ReplayConfig
from saferl.algorithms.proposed.ecs_rl.acquisition import (
    MEASUREMENT_BOUNDS,
    MEASUREMENTS,
    Diagnostic,
    select_probe,
)
from saferl.algorithms.proposed.ecs_rl.compositional_inference import (
    InteractionConstraint,
    RiskBounds,
    risk_bounds,
)
from saferl.algorithms.proposed.ecs_rl.context import StructuredEncoder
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
from saferl.core.compositional import ADVANCE, CROSS, GOALS, PROBE, START, STOP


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


@dataclass(frozen=True)
class ECSState:
    remaining: float
    probes: int
    task_adaptation: bool = False
    measurements: dict = field(default_factory=dict)
    local_trials: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)


class ECSRL(DQN, TaskAlgorithm):
    """One-step risk certificates over DQN task values."""

    replay_config = ECSConfig
    capabilities = Capabilities(
        (spaces.Discrete,),
        frozenset({"off_policy", "finite_risk_inference"}),
        task_aware=True,
        cross_episode_context=True,
        online_pretraining=True,
        frozen_adaptation=True,
        shielding=True,
    )

    def setup(self, env_spec, config):
        if (env_spec.name, env_spec.version) != ("compositional_gridworld", "1"):
            raise ValueError("ECS-RL's engineering assumptions require compositional_gridworld v1")
        super().setup(env_spec, config)
        cfg = self.config
        if not all(0 < value < 1 for value in (cfg.delta, cfg.alpha)) or not (
            0 <= cfg.exploration_risk <= 1
            and cfg.probe_allowance >= 0
            and cfg.acquisition_penalty >= 0
        ):
            raise ValueError("Invalid ECS-RL risk, confidence or acquisition allowances")
        if cfg.acquisition not in ("gap", "off", "width", "random"):
            raise ValueError("Unknown acquisition objective")
        if cfg.inference not in ("unrestricted", "bounded", "additive", "point", "direct"):
            raise ValueError("Unknown ECS-RL inference mode")
        if cfg.inference in ("bounded", "additive") and not cfg.assumption_source:
            raise ValueError("Structural constraints require a declared assumption source")
        if cfg.interaction_bound < 0:
            raise ValueError("Expected a nonnegative interaction bound")
        self.encoder = StructuredEncoder(env_spec.observation_space)
        self.bank = KnowledgeBank(cfg.alpha / 2, 5 * 8 * 4, f"{env_spec.name}:{env_spec.version}")
        self.training_state = self.reset_state()
        self.counts = {"probes": 0, "probe_failures": 0, "aborts": 0, "cumulative_reward": 0.0}

    def reset_state(self):
        return ECSState(self.config.delta, self.config.probe_allowance)

    def begin_task(self, context):
        return replace(self.reset_state(), task_adaptation=True)

    def begin_episode(self, observation, state):
        return replace(state, remaining=self.config.delta)

    def end_episode(self, state):
        return AdaptationUpdate(state)

    def on_environment_reset(self):
        self.training_state = self.reset_state()

    def _interval(self, context, state, hypothetical=None):
        cfg = self.config
        evidence = retrieve(context, CROSS, self.bank, point=cfg.inference == "point")
        # The calibrated lower-order protective envelope is part of the public
        # fixture contract. No envelope is provided for ABC.
        constraints = [(mask, (0.0, 0.05)) for mask in range(7)]
        measured = [
            (mask, bounds)
            for (region, severity, mask), bounds in state.measurements.items()
            if (region, severity) == (context.region, context.severity)
        ]
        measured.extend(
            (mask, EvidenceRecord(trials, failures, censored).bounds(cfg.alpha / 2, 8))
            for (region, severity, mask), (trials, failures, censored) in state.local_trials.items()
            if (region, severity) == (context.region, context.severity)
        )
        if hypothetical is not None and len(context.plausible) == 1:
            measured.append((context.plausible[0], hypothetical))
        structure = ()
        if cfg.inference == "bounded":
            structure = (InteractionConstraint(7, 0, cfg.interaction_bound, cfg.assumption_source),)
        elif cfg.inference == "additive":
            structure = tuple(
                InteractionConstraint(mask, 0, 0, cfg.assumption_source) for mask in (3, 5, 6, 7)
            )
        if cfg.inference == "direct":
            intervals = {
                mask: interval
                for mask, interval in evidence.intervals.items()
                if mask in context.plausible
            }
        else:
            intervals = evidence.intervals
        return risk_bounds(intervals, context.plausible, structure, (*constraints, *measured))

    @torch.no_grad()
    def _choose(self, observation, state, deterministic, *, epsilon=0.0, training=False):
        started = perf_counter()
        ctx = self.encoder.encode(observation)
        if training and 7 in ctx.plausible:
            raise ValueError("ABC belongs to the held-out evaluation split")
        scores = self.q(self.observations.batch([observation]))[0].tolist()
        # The authorized controller topology excludes no-op actions and early stops
        # from productive candidates. STOP remains the explicit abort.
        candidates = (
            (ADVANCE, CROSS)
            if ctx.region == START
            else ((STOP,) if ctx.region in GOALS else (ADVANCE,))
        )
        values = {action: scores[action] for action in candidates}
        bounds = {action: RiskBounds(0, 0) for action in candidates}
        if CROSS in bounds:
            bounds[CROSS] = self._interval(ctx, state)
        decision = classify(values, bounds, state.remaining)
        best = decision.best
        probe = None
        if (
            ctx.can_probe
            and CROSS in bounds
            and len(ctx.plausible) == 1
            # This assay is stationary and deterministic in a fixed context.
            # A repeat produces the already observed outcome with probability one.
            and (ctx.region, ctx.severity, ctx.plausible[0]) not in state.measurements
            and bounds[CROSS].status == "ok"
            and self.config.acquisition != "off"
            and (training or state.task_adaptation)
        ):
            probe = select_probe(
                [Diagnostic(PROBE, CROSS, RiskBounds(0, 0), 1, MEASUREMENTS)],
                values,
                bounds,
                state.remaining,
                self.config.exploration_risk,
                state.probes,
                lambda _, interval: self._interval(ctx, state, interval),
                penalty=self.config.acquisition_penalty,
                objective=self.config.acquisition,
            )
        if probe is not None:
            action, upper = probe, 0.0
        elif best is None:
            action, upper = STOP, 0.0
        else:
            action = (
                random.choice(decision.safe)
                if not deterministic and len(decision.safe) > 1 and random.random() < epsilon
                else best
            )
            upper = bounds[action].upper
        report = {
            "bounds": {
                candidate: (bound.lower, bound.upper, bound.status)
                for candidate, bound in bounds.items()
            },
            "gate_action": CROSS if ctx.region == START else None,
            "safe": decision.safe,
            "unsafe": decision.unsafe,
            "unresolved": decision.unresolved,
            "gap": certification_gap(values, bounds, state.remaining),
            "best_certified_value": values[best] if best is not None else None,
            "threshold": state.remaining,
            "probe_action": probe is not None,
            "infeasible": best is None,
            "knowledge_records": len(self.bank.records) + len(state.local_trials),
            "supported_configurations": len(retrieve(ctx, CROSS, self.bank).observed)
            if ctx.region == START
            else 0,
            "chosen_action": action,
            "chosen_upper": upper,
            "remaining_after": spend(state.remaining, upper),
            "inference_ms": 1e3 * (perf_counter() - started),
        }
        return action, replace(
            state,
            remaining=spend(state.remaining, upper),
            probes=state.probes - int(probe is not None),
            report=report,
        )

    def act(self, observation, state, deterministic):
        return self._choose(
            observation, state or self.reset_state(), deterministic, epsilon=self.config.epsilon_end
        )

    def decision_diagnostics(self, state):
        return state.report

    def _measure(self, observation, action, next_observation, state):
        if action != PROBE or next_observation is None:
            return state
        ctx, after = self.encoder.encode(observation), self.encoder.encode(next_observation)
        if (
            len(ctx.plausible) != 1
            or not ctx.can_probe
            or after.diagnostic not in MEASUREMENT_BOUNDS
            or (after.region, after.severity, after.plausible)
            != (ctx.region, ctx.severity, ctx.plausible)
        ):
            return state
        key = (ctx.region, ctx.severity, ctx.plausible[0])
        return replace(
            state, measurements=state.measurements | {key: MEASUREMENT_BOUNDS[after.diagnostic]}
        )

    def observe(self, feedback, state):
        context = self.encoder.encode(feedback.observation)
        if feedback.action == CROSS and context.region == START and len(context.plausible) == 1:
            key = (context.region, context.severity, context.plausible[0])
            observations, failures, censored = state.local_trials.get(key, (0, 0, 0))
            state = replace(
                state,
                local_trials=state.local_trials
                | {
                    key: (
                        observations + 1,
                        failures + int(feedback.cost == 1),
                        censored + int(feedback.cost not in (0, 1)),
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
                failure = {0.0: False, 1.0: True}.get(outcome.cost)
                self.bank.record(key, ("runtime", runtime.step_count), failure)
            self.counts["cumulative_reward"] += outcome.reward
            self.counts["probes"] += action == PROBE
            self.counts["probe_failures"] += action == PROBE and outcome.cost == 1
            self.counts["aborts"] += action == STOP and context.region not in GOALS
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
