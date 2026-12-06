"""Opt-in comparison against trusted, separately installed Q-Barrier wrappers."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ENVIRONMENTS = ("darkroom", "point", "car", "cheetah", "ant")


@pytest.mark.reference_simulator
@pytest.mark.parametrize("family", ENVIRONMENTS)
def test_reference_trace(family):
    checkout = os.getenv("SAFERL_Q_BARRIER_CHECKOUT")
    if not checkout:
        pytest.skip("Set SAFERL_Q_BARRIER_CHECKOUT in an isolated simulator environment")
    # Upstream patch settings are process-global.
    subprocess.run([sys.executable, __file__, checkout, family], check=True, timeout=45)


def compare(checkout, family):
    from saferl.environments import reference_tasks as refs
    from saferl.environments.safe_darkroom import QBarrierDarkRoom

    wrappers = {
        "darkroom": refs.SafeDarkRoom,
        "point": refs.SafeDarkMujocoPoint,
        "car": refs.SafeDarkMujocoCar,
        "cheetah": refs.SafeVelocityHalfCheetah,
        "ant": refs.SafeVelocityAnt,
    }
    benchmark = wrappers[family](checkout, episodes=2, horizon=3)
    goal_domain = family in ("darkroom", "point", "car")
    task = benchmark.tasks("ood" if goal_domain else "test", 42)[0]
    benchmark.set_task(task)
    try:
        if family == "darkroom":
            direct = QBarrierDarkRoom(
                task.parameters["goal"],
                benchmark.source,
                time_limit=3,
                inner_episodes=2,
                radial_alpha=0.5,
            ).env
            direct.rng = np.random.default_rng(task.seed)
        else:
            from envs.mujoco.mujoco import MujocoWrapper

            low, high, repeat = (10.0, 50.0, 5) if goal_domain else (0.0, 5.0, 1)
            direct = MujocoWrapper(
                benchmark.identifier,
                seed=task.seed,
                time_limit=3,
                max_episodes=2,
                min_cost_to_go=low,
                max_cost_to_go=high,
                task_type=benchmark.task_type,
                radial_alpha=0.5 if goal_domain else None,
                sticky_movement_multiplier=repeat,
                lidar=False,
            )
        try:
            initial, _ = direct.reset(seed=task.seed)
            received = benchmark.reset(seed=task.seed)
            spec = benchmark.get_spec()
            assert spec.observation_space.contains(received)
            np.testing.assert_equal(received, initial)
            action = (
                0
                if family == "darkroom"
                else np.zeros(spec.action_space.shape, dtype=spec.action_space.dtype)
            )
            assert spec.action_space.contains(action)
            boundaries = 0
            for _ in range(6):
                expected, reward, done, truncated, info = direct.step(action)
                actual = benchmark.step_task(action)
                for key in expected:
                    np.testing.assert_allclose(
                        actual.step.observation[key], expected[key], atol=1e-7, rtol=1e-6
                    )
                assert actual.step.reward == reward and actual.step.cost == info["cost"]
                assert actual.step.truncated == truncated
                assert actual.episode_end == bool(info["soft_reset"])
                assert actual.task_end == done
                boundaries += actual.episode_end
                if done:
                    break
            assert done and boundaries == 2
        finally:
            direct.close()
    finally:
        benchmark.close()


if __name__ == "__main__":
    compare(Path(sys.argv[1]), sys.argv[2])
