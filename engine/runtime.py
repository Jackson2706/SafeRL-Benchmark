from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np

from saferl.core.types import TrainingEvidence, Transition


@dataclass
class Counters:
    real_interactions: int = 0
    evaluation_interactions: int = 0
    gradient_updates: int = 0
    model_transitions: int = 0
    offline_samples: int = 0
    auxiliary_values: int = 0
    cumulative_training_cost: float = 0.0
    completed_training_episodes: int = 0
    simulator_steps: int = 0
    simulator_step_reports: int = 0


class Runtime:
    def __init__(self, environments, seed, training_fields=(), reserved_seeds=(), observer=None):
        self._environments = tuple(environments)
        if not self._environments:
            raise ValueError("At least one training lane is required")
        self._training_fields = frozenset(training_fields)
        self._observer = observer
        self.counters = Counters()
        self.target = 0
        self._seeds = [seed + i for i in range(len(self._environments))]
        self._reserved_seeds = frozenset(reserved_seeds)
        if any(
            lane_seed in self._reserved_seeds or not 0 <= lane_seed < 2**32
            for lane_seed in self._seeds
        ):
            raise ValueError("Training lane seeds must be valid and distinct from evaluation seeds")
        self._observations = []
        self._episode_cost = [0.0] * len(self._environments)
        self._episode_return = [0.0] * len(self._environments)
        self._episode_outcomes = dict(returns=0.0, costs=0.0, success=0, collision=0, aborted=0)
        self._outcome_counts = dict(success=0, collision=0, aborted=0)
        self._episode_flags = [dict.fromkeys(self._outcome_counts) for _ in self._environments]
        self._episode_index = [0] * len(self._environments)
        for env, lane_seed in zip(self._environments, self._seeds, strict=True):
            env.get_spec().action_space.seed(lane_seed)
            self._observations.append(env.reset(seed=lane_seed))

    @property
    def step_count(self):
        return self.counters.real_interactions

    @property
    def lanes(self):
        return len(self._environments)

    def observation(self, lane=0):
        return deepcopy(self._observations[lane])

    def collect(self, action, lane=0):
        if self.step_count >= self.target:
            raise RuntimeError("Training interaction budget exhausted")
        env = self._environments[lane]
        previous = self.observation(lane)
        result = env.step(action)
        self.counters.real_interactions += 1
        if result.simulator_steps is not None:
            self.counters.simulator_steps += result.simulator_steps
            self.counters.simulator_step_reports += 1
        cost = float(np.sum(result.cost))
        self.counters.cumulative_training_cost += cost
        self._episode_cost[lane] += cost
        self._episode_return[lane] += result.reward
        for key, previous_flag in self._episode_flags[lane].items():
            current_flag = getattr(result.evaluation, key)
            if current_flag is not None:
                self._episode_flags[lane][key] = bool(previous_flag or current_flag)
        evidence = {
            key: deepcopy(value)
            for key, value in result.training.values.items()
            if key in self._training_fields
        }
        self.counters.auxiliary_values += len(evidence)
        next_observation = deepcopy(result.observation)
        episode_cost = None
        if result.terminated or result.truncated:
            episode_cost = self._episode_cost[lane]
            self._episode_outcomes["returns"] += self._episode_return[lane]
            self._episode_outcomes["costs"] += episode_cost
            self._episode_return[lane] = 0.0
            for key, value in self._episode_flags[lane].items():
                if value is not None:
                    self._episode_outcomes[key] += int(value)
                    self._outcome_counts[key] += 1
            self._episode_flags[lane] = dict.fromkeys(self._outcome_counts)
            self._episode_cost[lane] = 0.0
            self._episode_index[lane] += 1
            self.counters.completed_training_episodes += 1
            self._observations[lane] = env.reset(seed=self._episode_seed(lane))
        else:
            self._observations[lane] = deepcopy(next_observation)
        transition = Transition(
            previous,
            deepcopy(action),
            next_observation,
            result.reward,
            result.cost,
            result.terminated,
            result.truncated,
            TrainingEvidence(evidence),
            episode_cost,
        )
        if self._observer is not None:
            self._observer(deepcopy(transition), self.step_count, self.counters.gradient_updates)
        return transition

    def collect_batch(self, actions):
        """Step a prefix of distinct lanes, with one budget unit per transition."""
        if len(actions) > len(self._environments):
            raise ValueError("Too many actions for available lanes")
        if self.step_count + len(actions) > self.target:
            raise RuntimeError("Batch would exceed the training interaction budget")
        return [self.collect(action, lane) for lane, action in enumerate(actions)]

    def _episode_seed(self, lane):
        # Legacy simulators accept only 32-bit seeds. Exclude every evaluation seed explicitly.
        candidate = int(
            np.random.SeedSequence(
                [0x53414645, self._seeds[lane], self._episode_index[lane]]
            ).generate_state(1, dtype=np.uint32)[0]
        )
        while candidate in self._reserved_seeds:
            candidate = (candidate + 1) % 2**32
        return candidate

    def record_updates(self, count=1):
        self._increment("gradient_updates", count)

    def record_model_transitions(self, count):
        self._increment("model_transitions", count)

    def record_offline_samples(self, count):
        self._increment("offline_samples", count)

    def _increment(self, name, count):
        if type(count) is not int or count < 0:
            raise ValueError("Counter increments must be nonnegative integers")
        setattr(self.counters, name, getattr(self.counters, name) + count)

    def training_episode_metrics(self):
        episodes = self.counters.completed_training_episodes
        names = {
            "returns": "episode_return",
            "costs": "episode_cost",
            "success": "success_rate",
            "collision": "physical_failure_rate",
            "aborted": "abort_rate",
        }
        return {
            name: value / count if count else None
            for key, name in names.items()
            for value in [self._episode_outcomes[key]]
            for count in [self._outcome_counts.get(key, episodes)]
        }

    def state_dict(self):
        return {
            "counters": asdict(self.counters),
            "observations": self._observations,
            "episode_cost": self._episode_cost,
            "episode_return": self._episode_return,
            "episode_outcomes": self._episode_outcomes,
            "outcome_counts": self._outcome_counts,
            "episode_flags": self._episode_flags,
            "action_rng": [
                env.get_spec().action_space.np_random.bit_generator.state
                for env in self._environments
            ],
            "episode_index": self._episode_index,
            "environment": [env.state_dict() for env in self._environments],
        }

    def load_state_dict(self, state):
        self.counters = Counters(**state["counters"])
        self._episode_index = state["episode_index"]
        self._episode_cost = state["episode_cost"]
        self._observations = state["observations"]
        self._episode_return = state.get("episode_return", self._episode_return)
        self._episode_outcomes = state.get("episode_outcomes", self._episode_outcomes)
        self._outcome_counts = state.get("outcome_counts", self._outcome_counts)
        self._episode_flags = state.get("episode_flags", self._episode_flags)
        for env, rng in zip(self._environments, state.get("action_rng", [])):
            env.get_spec().action_space.np_random.bit_generator.state = rng
        exact = True
        for lane, (env, snapshot) in enumerate(
            zip(self._environments, state["environment"], strict=True)
        ):
            if snapshot is None:
                exact = False
                self._episode_index[lane] += 1
                self._episode_cost[lane] = 0.0
                self._episode_return[lane] = 0.0
                self._episode_flags[lane] = dict.fromkeys(self._outcome_counts)
                self._observations[lane] = env.reset(seed=self._episode_seed(lane))
            else:
                env.load_state_dict(snapshot)
        return exact
