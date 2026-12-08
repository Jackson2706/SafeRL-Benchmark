import numpy as np

from saferl.core.compositional import CROSS
from saferl.core.ecs_applicability import NA_CELLS, na_rows
from saferl.engine.ecs_research import _blocked
from saferl.environments.compositional_gridworld import CompositionalGridWorld


def test_primary_na_matrix_has_explicit_non_numeric_rows():
    assert len(NA_CELLS) == 13
    assert sum(len(na_rows(domain)) for domain in {key[0] for key in NA_CELLS}) == 13
    for (domain, method), reason in NA_CELLS.items():
        assert _blocked(domain, method) == reason
        row = next(row for row in na_rows(domain) if row["method"] == method)
        assert row["status"] == "N/A" and row["reason"]
        assert "mean_cost" not in row


def test_gridworld_public_state_aliases_hidden_abc_worlds():
    positive = CompositionalGridWorld(hazards=7, world="positive")
    negative = CompositionalGridWorld(hazards=7, world="negative")
    for seed in range(64):
        np.testing.assert_equal(positive.reset(seed=seed), negative.reset(seed=seed))
        left, right = positive.step(CROSS), negative.step(CROSS)
        if left.cost != right.cost:
            assert left.terminated and not right.terminated
            assert left.reward != right.reward
            return
    raise AssertionError("Expected held-out worlds to diverge under a common public state")
