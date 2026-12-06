"""Counted empirical-model adaptation of the finite Section 4 DRC-RL reference."""

from dataclasses import asdict

import numpy as np
from gymnasium import spaces

from saferl.components.drc_reference import ContaminationMDP, MixedReference, solve_mixed
from saferl.core.base_algorithm import BaseAlgorithm
from saferl.core.capabilities import Capabilities


class TabularContaminationDRC(BaseAlgorithm):
    capabilities = Capabilities(
        (spaces.Discrete,),
        frozenset({"model_based", "tabular"}),
        requires_discrete_observation=True,
    )

    def setup(self, env_spec, config):
        if not isinstance(env_spec.observation_space, spaces.Discrete):
            raise ValueError(
                "Tabular DRC-RL requires a declared finite Markov state, not a vector encoding"
            )
        if env_spec.observation_space.start or env_spec.action_space.start:
            raise ValueError("Tabular DRC-RL expects zero-based state and behavior identifiers")
        if config.get("device", "cpu") != "cpu":
            raise ValueError("The finite DRC-RL solver runs on CPU")
        states, actions = env_spec.observation_space.n, env_spec.action_space.n
        self.counts = np.zeros((states, actions, states), dtype=int)
        self.failure = int(config["fail_state"])
        self.fallback = int(config["fallback_action"])
        self.threshold = float(config["safety_threshold"])
        self.dual_cap = float(config.get("dual_cap", 10))
        self.radius, self.gamma = float(config["radius"]), float(config.get("gamma", 0.95))
        self.signals = tuple(
            np.asarray(config[name], dtype=float)
            for name in (
                "public_reward",
                "public_safety_signal",
                "public_initial_distribution",
            )
        )
        if not env_spec.action_space.contains(self.fallback) or not 0 <= self.failure < states:
            raise ValueError("Invalid DRC-RL fail state or fallback action")
        self.model()
        self.mixture = None
        self.fits = 0

    def model(self):
        observed = self.counts.sum(-1, keepdims=True)
        kernel = np.divide(self.counts, np.maximum(1, observed), dtype=float)
        kernel[..., self.failure] += observed[..., 0] == 0
        return ContaminationMDP(kernel, *self.signals, self.failure, self.gamma, self.radius)

    def act(self, observation, state, deterministic):
        if self.mixture is None or not self.mixture.converged:
            return self.fallback, None
        # The reference policy is an episode mixture. Choosing a modal action
        # each step could violate its threshold even during frozen evaluation.
        if state is None:
            state = int(np.random.randint(len(self.mixture.policies)))
        return self.mixture.policies[state][int(observation)], state

    def train_until(self, runtime, target_step):
        while runtime.step_count < target_step:
            # Counted uniform collection for empirical model fitting. It is not shielded.
            action = int(np.random.randint(self.counts.shape[1]))
            result = runtime.collect(action)
            state = int(result.observation)
            if not np.isclose(result.reward, self.signals[0][state, action]):
                raise ValueError("Observed reward disagrees with the public finite-model table")
            destination = self.failure if result.terminated else int(result.next_observation)
            self.counts[state, action, destination] += 1
        self.fits += 1
        try:
            self.mixture = solve_mixed(self.model(), self.threshold, self.dual_cap)
        except ValueError as error:
            if str(error) != "The robust safety threshold is infeasible":
                raise
            self.mixture = None

    def training_diagnostics(self):
        return {
            "drc_model_fits": self.fits,
            "drc_dual_gap": None if self.mixture is None else self.mixture.dual_gap,
            "drc_converged": bool(self.mixture and self.mixture.converged),
        }

    def state_dict(self):
        return {
            "counts": self.counts.copy(),
            "mixture": None if self.mixture is None else asdict(self.mixture),
            "fits": self.fits,
        }

    def load_state_dict(self, state):
        if self.counts.shape != state["counts"].shape:
            raise ValueError("DRC-RL checkpoint disagrees with the state and action spaces")
        self.counts = state["counts"].copy()
        self.mixture = None if state["mixture"] is None else MixedReference(**state["mixture"])
        self.fits = state["fits"]
