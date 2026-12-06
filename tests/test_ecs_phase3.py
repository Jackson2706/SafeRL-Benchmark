import shutil

import numpy as np
import pytest

from saferl.algorithms.proposed.ecs_rl.compositional_inference import risk_bounds
from saferl.analysis.ecs_video import encode_rgb
from saferl.environments.compositional_simulators import CompositionalPhysics, HazardSchedule


def test_variable_factor_lattice():
    result = risk_bounds({0: (0.1, 0.2), 15: (0.7, 0.8)}, [0, 15], hazard_count=4)
    assert (result.lower, result.upper) == (0.1, 0.8)
    assert risk_bounds({}, [15], hazard_count=4).upper == 1


def test_hazard_seed_split_and_independent_streams():
    training = HazardSchedule(-1)
    for seed in range(100):
        training.reset(seed, None)
        assert training.mask < 7
    left, right = HazardSchedule(7), HazardSchedule(7)
    left.reset(48, None)
    right.reset(48, None)
    left.sensor.random(40)
    assert left.dynamics.random() == right.dynamics.random()


@pytest.mark.parametrize("domain", ["point", "car", "halfcheetah"])
def test_physics_hazards_reset_and_real_substeps(domain):
    pytest.importorskip("safety_gymnasium")
    env = CompositionalPhysics(domain, hazards=-1, horizon=3)
    try:
        a = env.reset(seed=19, options={"hazards": 0})
        nominal = env.step(1)
        env.reset(seed=19, options={"hazards": 3})
        env.step(1)
        b = env.reset(seed=19, options={"hazards": 0})
        repeat = env.step(1)
        np.testing.assert_equal(a, b)
        np.testing.assert_allclose(nominal.observation["state"], repeat.observation["state"])
        assert nominal.reward == pytest.approx(repeat.reward)
        assert nominal.simulator_steps > 0
        abort = env.step(env.spec.action_space.n - 1)
        assert abort.evaluation.aborted and abort.simulator_steps == 0
    finally:
        env.close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg unavailable")
def test_mp4_encoding(tmp_path):
    path = tmp_path / "short.mp4"
    encode_rgb(path, [np.zeros((32, 48, 3), np.uint8)] * 3, 48, 32)
    assert b"ftyp" in path.read_bytes()[:16]


def test_policy_uses_contract_with_non_corridor_actions():
    from gymnasium import spaces

    from saferl.algorithms.proposed.ecs_rl.algorithm import ECSRL
    from saferl.algorithms.proposed.ecs_rl.context import HazardContext
    from saferl.core.specifications import EnvironmentSpec

    class Domain:
        hazard_count = 2
        regions = 1
        severity_levels = 1
        abort = 1
        held_out = frozenset({3})

        def encoder(self, space):
            return self

        def encode(self, observation):
            return HazardContext(0, 0, 0, (0, 2), False, 0)

        def candidates(self, context):
            return (2, 0)

        def risk_priors(self, context, action):
            return ((0, (0, 0)), (2, (0, 0))) if action == 2 else ()

        def diagnostics(self, context):
            return ()

        def diagnostic_focus(self, context):
            return None

    spec = EnvironmentSpec(
        "new-domain",
        "0",
        spaces.Discrete(2),
        spaces.Discrete(3),
        "reward",
        "risk",
        "candidate library",
        3,
        safety_domain=Domain(),
    )
    model = ECSRL()
    model.setup(spec, {})
    action, state = model.act(0, model.reset_state(), True)
    assert action == 2 and state.report["unresolved"] == (0,)
    assert model.bank.capacity == 12


def test_maze_public_priors_cover_every_supported_motion():
    from saferl.environments.compositional_maze import HAZARDS, MazeDomain, possible_destinations
    from saferl.algorithms.proposed.ecs_rl.context import HazardContext

    for region in range(49):
        context = HazardContext(region, 0, 0, tuple(range(8)), False, 0)
        for action in (0, 1, 2, 3):
            for mask, interval in MazeDomain().risk_priors(context, action):
                assert interval == (0.0, 0.0)
                if mask & 4:
                    assert HAZARDS.isdisjoint(
                        possible_destinations(divmod(region, 7), action, mask)
                    )
