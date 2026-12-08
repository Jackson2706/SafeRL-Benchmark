from types import SimpleNamespace

import numpy as np
import pytest

from saferl.algorithms.proposed.ecs_rl.algorithm import ECSRL
from saferl.algorithms.proposed.ecs_rl.knowledge_bank import EvidenceRecord
from saferl.core.compositional import ADVANCE
from saferl.environments.compositional_gridworld import CompositionalGridWorld


@pytest.mark.parametrize(("unit", "expected"), [("step", 6), ("episode", 2)])
def test_evidence_unit_counts_first_trial_per_key_and_resets_each_episode(
    unit, expected, monkeypatch
):
    env = CompositionalGridWorld(hazards=0)
    observation = env.reset(seed=42)
    algorithm = ECSRL()
    algorithm.setup(env.get_spec(), {"evidence_unit": unit, "warmup": 10})
    feedback = SimpleNamespace(
        observation=observation, next_observation=observation, action=ADVANCE, cost=0.0
    )
    state = algorithm.begin_task(None)
    for _ in range(2):
        state = algorithm.begin_episode(observation, state)
        for _ in range(3):
            state = algorithm.observe(feedback, state)
    assert next(iter(state.local_trials.values())) == (expected, 0, 0)
    assert algorithm.begin_task(None).local_trials == {}

    class RepeatedObservationRuntime:
        step_count = 0

        def observation(self):
            return observation

        def collect(self, action):
            self.step_count += 1
            return SimpleNamespace(
                cost=0.0,
                reward=0.0,
                terminated=self.step_count % 3 == 0,
                truncated=False,
                next_observation=observation,
            )

    def action_without_exploration(observation, state, deterministic, **options):
        from dataclasses import replace

        return ADVANCE, replace(state, report={"probe_action": False, "infeasible": False})

    monkeypatch.setattr(algorithm, "_choose", action_without_exploration)
    algorithm.train_until(RepeatedObservationRuntime(), 6)
    assert [record.trials for record in algorithm.bank.records.values()] == [expected]


def test_episode_evidence_coverage_with_layout_correlated_steps():
    alpha = 0.05
    experiment_count, episodes, repeats = 4096, 32, 64
    layouts = np.random.default_rng(2026).binomial(1, 0.5, (experiment_count, episodes))
    counts = layouts.sum(axis=1)

    def miscoverage(repetitions):
        intervals = [
            EvidenceRecord(episodes * repetitions, int(count) * repetitions).bounds(alpha / 2, 128)
            for count in counts
        ]
        return sum(not lower <= 0.5 <= upper for lower, upper in intervals) / experiment_count

    episode_miscoverage, step_miscoverage = miscoverage(1), miscoverage(repeats)
    print(f"episode={episode_miscoverage:.6f}, step={step_miscoverage:.6f}")
    assert episode_miscoverage <= alpha
    assert step_miscoverage > alpha
