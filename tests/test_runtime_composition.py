import numpy as np
import pytest

from saferl.algorithms.off_policy.runtime_composition import (
    Primitive,
    compose,
    extended_reward,
    goal_values,
)


def test_reward_hierarchy_and_labeled_edges():
    bad = Primitive(2, negated=True)
    kwargs = {"eta": 9, "semantics": "ps"}
    assert extended_reward(bad, 4, 1, 0, 2, False, False, **kwargs) == pytest.approx(-8.1)
    assert extended_reward(bad, 4, 1, 2, 2, False, False, **kwargs) == -0.1
    assert extended_reward(bad, 4, 4, 1, 1, True, False, **kwargs) == 1
    assert extended_reward(bad, 4, 4, 2, 2, True, False, **kwargs) == pytest.approx(-8.1)
    assert extended_reward(bad, 4, 3, 0, 0, True, False, **kwargs) == pytest.approx(-72.9)


def test_exact_shared_dynamics_distinguishes_mv_ps():
    # Short path through restricted state 1 versus a longer path through two
    # distinct transit labels. Every row offers a STOP action.
    model = [
        [(1, False), (2, False), (0, True)],
        [(4, False), (1, False), (1, True)],
        [(3, False), (2, False), (2, True)],
        [(4, False), (3, False), (3, True)],
        [(4, False), (4, False), (4, True)],
    ]
    labels = [0, 2, 4, 8, 1]
    primitives = {
        "goal": Primitive(1),
        "restricted": Primitive(2),
        "not_restricted": Primitive(2, True),
        "not_both": Primitive(6, True),
        "universal": Primitive(constant=True),
        "empty": Primitive(constant=False),
    }
    expr = ("&", "goal", ("!", "restricted"))
    mv = goal_values(model, labels, primitives, [4], 6, eta=9, semantics="mv")
    ps = goal_values(model, labels, primitives, [4], 6, eta=9, semantics="ps")
    assert np.argmax(compose(expr, mv, "mv")[0, 0]) == 0
    assert np.argmax(compose(expr, ps, "ps")[0, 0]) == 1
    np.testing.assert_equal(
        compose(("|", "goal", "restricted"), mv, "mv"), np.maximum(mv["goal"], mv["restricted"])
    )
    np.testing.assert_equal(compose(("!", "restricted"), ps, "ps"), ps["not_restricted"])
    np.testing.assert_equal(compose(("!", "both"), ps, "ps"), ps["not_both"])
    with pytest.raises(ValueError, match="normal"):
        compose(("!", ("|", "goal", "restricted")), ps, "ps")
