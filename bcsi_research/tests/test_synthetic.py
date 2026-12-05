import numpy as np

from bcsi.envs.synthetic.finite import FinitePrototypeWorld, FiniteWorldSpec


def test_oracle_risk_is_belief_times_aligned_consequence(rng):
    P = (0.9 * np.eye(4) + 0.1 / 4).tolist()
    spec = FiniteWorldSpec(M=4, noise_P=P, r=[[.9, .1, .4, 0.]], b_anchored=[.4, .3, .2, .1], support=[[1, 1, 1, 1]])
    w = FinitePrototypeWorld(spec, rng); o = w.oracle()
    assert np.isclose(o["q_true"][0], np.dot([.4, .3, .2, .1], [.9, .1, .4, 0.]))


def test_bridge_budgets_are_nested_prefixes(rng):
    spec = FiniteWorldSpec(M=4, noise_P=np.eye(4).tolist(), r=[[0, 0, 0, 0]], b_anchored=[.25] * 4,
                           support=[[1] * 4], bridge_budgets=(10, 50))
    c = FinitePrototypeWorld(spec, rng).bridge_counts_nested()
    assert (c[50] >= c[10]).all() and c[10].sum() == 10
