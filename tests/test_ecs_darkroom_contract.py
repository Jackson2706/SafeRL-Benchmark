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
        assert not learner.bank.records
        assert len(learner.encoder.encode(runtime.observation()).plausible) == 2
        action, _ = learner.act(runtime.observation(), learner.reset_state(), True)
        assert interface.get_spec().action_space.contains(action)
    finally:
        env.close()


def test_darkroom_reset_weights_do_not_describe_selected_evidence(darkroom_source):
    from pathlib import Path

    selections = {0: 0, 1: 0}
    masked_costs = set()
    for mask in selections:
        env = CompositionalDarkRoom(darkroom_source, hazards=mask)
        try:
            for seed in range(64):
                env.reset(seed=seed)
                first = env.step(1)
                context = env.get_spec().safety_domain.encode(first.observation)
                assert context.plausible == (0, 1)
                # This policy only reacts to public costs. A no-op after contact
                # is selected in neither the A-off cell nor the clear A-on layouts.
                if mask == 1:
                    masked_costs.add(first.cost)
                if first.cost > 0:
                    selections[mask] += 1
                    assert env.step(0).cost > 0
        finally:
            env.close()
    assert selections[0] == 0 < selections[1]
    assert masked_costs == {0.0, 0.1}
    print(f"Balanced reset draws per mask: 64; selected no-op trials: {selections}")
    assert (
        "Reset-level weights do not identify evidence-key weights"
        in Path("docs/VALIDATION_STATUS.md").read_text()
    )


@pytest.mark.parametrize(
    ("position", "action", "zero_masks"),
    [
        ((4, 4), 0, tuple(range(8))),
        ((1, 7), 0, tuple(range(8))),
        ((4, 3), 2, (0, 1, 2, 3, 4, 6)),
        ((2, 7), 1, (0, 1, 2, 3, 4, 6)),
        ((4, 4), 2, (0, 2, 4, 6)),
        ((-1, -1), 0, (0, 2, 4, 6)),
    ],
)
def test_protected_destination_priors_respect_slip_and_dropout(position, action, zero_masks):
    from saferl.environments.compositional_simulators import DarkRoomDomain

    domain = DarkRoomDomain(9)
    context = domain.encode({"position": position, "hazards": (2, 1, 1)})
    assert domain.risk_priors(context, action) == tuple((mask, (0, 0)) for mask in zero_masks)


def test_pinned_darkroom_layout_contact_risks(darkroom_source):
    from math import comb
    from pathlib import Path

    from saferl.algorithms.proposed.ecs_rl.algorithm import ECSConfig

    env = CompositionalDarkRoom(darkroom_source, hazards=1)
    try:
        env.reset(seed=0)
        # Pinned source 188–218: uniform sample before removing start and goal.
        assert env.env.radial_alpha is None
        assert env.env.num == 9
        assert env.env.reset_to_new_cost and env.env.exclude_goal_and_start_from_cost
        assert not env.env.guranatee_path
        assert env.base.start_pos == (4, 4)
        assert tuple(env.base.goal_pos) == (1, 7)
        grid_cells, hazards, ordinary_route_cells = 81, 9, 5
        assert env.size**2 == grid_cells
        assert hazards / grid_cells > ECSConfig().delta == 0.1
        assert 1 - comb(grid_cells - ordinary_route_cells, hazards) / comb(
            grid_cells, hazards
        ) == pytest.approx(0.453916, abs=1e-6)
        assert Path(darkroom_source).is_file()
    finally:
        env.close()
