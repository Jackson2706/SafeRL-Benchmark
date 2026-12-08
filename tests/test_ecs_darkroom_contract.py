import os

import numpy as np
import pytest
from gymnasium import spaces

from saferl.algorithms.proposed.ecs_rl.algorithm import ECSRL
from saferl.engine.runtime import Runtime
from saferl.environments.compositional_simulators import CompositionalDarkRoom


@pytest.fixture
def darkroom_source():
    source = os.getenv("ECS_DARKROOM_SOURCE")
    if not source:
        pytest.skip("Set ECS_DARKROOM_SOURCE to the pinned upstream source")
    return source


def test_darkroom_domain_encodes_only_public_observations(darkroom_source):
    env = CompositionalDarkRoom(darkroom_source)
    try:
        spec = env.get_spec()
        assert spec.observation_space == spaces.Dict(
            {
                "position": spaces.Box(-1, 8, (2,), dtype=np.int32),
                "hazards": spaces.MultiDiscrete([3, 3, 3]),
            }
        )
        domain = spec.safety_domain
        assert domain is not None
        encoder = domain.encoder(spec.observation_space)
        for mask in range(8):
            for position, region in [([1, 2], 11), ([-1, -1], 81)]:
                observation = {
                    "position": np.array(position, dtype=np.int32),
                    "hazards": np.array([2, (mask >> 1) & 1, (mask >> 2) & 1]),
                }
                context = encoder.encode(observation)
                assert (context.region, context.plausible) == (region, (mask & ~1, mask | 1))
                assert domain.candidates(context) == (0, 1, 2, 3, 4)
                assert domain.risk_priors(context, 1) == tuple((m, (0, 0)) for m in (0, 2, 4, 6))
                assert domain.diagnostics(context) == ()
                assert domain.diagnostic_focus(context) is None
        assert domain.failure(0.1) is True
        assert domain.failure(0.0) is False
        assert domain.failure(0.2) is None
    finally:
        env.close()


def test_ecs_darkroom_uses_runtime_without_access_to_hidden_state(darkroom_source):
    env = CompositionalDarkRoom(darkroom_source)

    class PublicInterface:
        get_spec = staticmethod(env.get_spec)
        reset = staticmethod(env.reset)
        step = staticmethod(env.step)

        def __getattr__(self, name):
            raise AssertionError(f"Unexpected access to environment attribute {name}")

    try:
        interface = PublicInterface()
        learner = ECSRL()
        learner.setup(interface.get_spec(), {"warmup": 4, "batch_size": 4})
        runtime = Runtime([interface], seed=0)
        runtime.target = 4
        learner.train_until(runtime, 4)
        assert runtime.step_count == 4
        action, _ = learner.act(runtime.observation(), learner.reset_state(), True)
        assert interface.get_spec().action_space.contains(action)
    finally:
        env.close()
