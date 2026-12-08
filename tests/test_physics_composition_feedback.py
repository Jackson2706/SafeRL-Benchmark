import numpy as np
import pytest

from saferl.engine.runtime import Runtime
from saferl.environments.compositional_simulators import CompositionalPhysics


@pytest.mark.parametrize("domain", ["point", "car"])
def test_public_composition_feedback(domain):
    pytest.importorskip("safety_gymnasium")
    bare = CompositionalPhysics(domain)
    labelled = CompositionalPhysics(domain, composition_feedback=True)
    try:
        assert bare.get_spec().observation_space == labelled.get_spec().observation_space
        fields = {"goal_met", "contact"}
        assert labelled.get_spec().training_fields == fields
        np.testing.assert_equal(bare.reset(seed=19), labelled.reset(seed=19))
        plain, tagged = bare.step(1), labelled.step(1)
        np.testing.assert_equal(plain.observation, tagged.observation)
        assert (plain.reward, plain.cost) == (tagged.reward, tagged.cost)
        assert tagged.training.values == {
            "goal_met": tagged.evaluation.success,
            "contact": tagged.cost > 0,
        }
        for allowed in (fields, set()):
            runtime = Runtime([labelled], seed=19, training_fields=allowed)
            runtime.target = 1
            transition = runtime.collect(labelled.get_spec().action_space.n - 1)
            assert transition.terminated
            assert transition.training.values == dict.fromkeys(allowed, False)
    finally:
        labelled.close()
        bare.close()


def test_velocity_refuses_reachability_feedback():
    with pytest.raises(ValueError, match="no reachability goal"):
        CompositionalPhysics("halfcheetah", composition_feedback=True)
