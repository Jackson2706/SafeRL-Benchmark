"""Correctness tests for the Sense-of-Danger environment (python -m pytest pilot/hsdl/test_sod.py)."""
import itertools
import numpy as np
from pilot.hsdl.env import make_sod, sod_policy, sod_outcome, sod_verify, SOD_R, SOD_PI, SOD_TRAIN_CUES


def brute_posterior(cue, e, rho=.6, eps=.15, E=3):
    """Enumerate X and onset f explicitly."""
    pi = SOD_PI[tuple(cue)]; w = [0., 0.]
    for x in (0, 1):
        a = rho if x else eps
        for f in range(E + 1):
            p = (pi if x else 1 - pi) / (E + 1)
            for t in range(E):
                if t < f:
                    p *= a if e[t] else 1 - a
                elif e[t]:
                    p = 0.
            w[x] += p
    return w[1] / sum(w)


def test_posterior_matches_enumeration():
    d = make_sod(400, D=5, seed=1)
    for i in range(400):
        assert abs(d["b"][i, -1] - brute_posterior(d["cue"][i], d["e"][i, :3])) < 1e-5


def test_posterior_calibrated_by_monte_carlo():
    d = make_sod(200000, D=2, seed=2)
    bins = np.digitize(d["b"][:, -1], np.linspace(0, 1, 11))
    for k in np.unique(bins):
        m = bins == k
        if m.sum() > 2000:
            assert abs(d["X"][m].mean() - d["b"][m, -1].mean()) < 0.01


def test_q_constant_on_checkpoints_and_risk_formula():
    d = make_sod(1000, D=20, seed=3)
    assert np.allclose(d["q"][:, 2:], d["q"][:, -1:], atol=1e-6)          # t >= E-1
    assert np.allclose(d["q"][..., 2], 0)
    assert np.allclose(d["q"][:, -1, 0], (1 - d["b"][:, -1]) * .05 + d["b"][:, -1] * .9, atol=1e-6)


def test_cues_hidden_state_not_in_obs_and_heldout():
    d = make_sod(5000, seed=4)
    assert not ((d["cue"] == (1, 1)).all(1)).any()
    assert np.all(d["obs"][:, 1:, :4] == 0) and np.all(d["obs"][:, 3:, 4] == 0)
    for c in SOD_TRAIN_CUES:            # prior per cue respected
        m = (d["cue"] == c).all(1)
        assert abs(d["X"][m].mean() - SOD_PI[c]) < 0.03


def test_policies_outcomes_verification():
    rng = np.random.default_rng(0)
    d = make_sod(100000, D=2, seed=5)
    a = sod_policy(d, "strict", rng); assert (a == 2).all()
    assert sod_outcome(d["X"], a, rng).sum() == 0                          # strict Phase II: zero violations
    a = sod_policy(d, "cautious", rng)
    y = sod_outcome(d["X"], a, rng)
    exp = (d["q"][:, -1, 1] * (a == 1)).mean()                              # expected violation rate
    assert abs(y.mean() - exp) < 0.002 and y.mean() < 0.015 and not (a == 0).any()
    m = (a == 1); assert abs(y[m].mean() - d["q"][m, -1, 1].mean()) < 0.01; print("cautious viol rate", y.mean(), "creep frac", m.mean())
    yk = sod_outcome(d["X"], np.zeros(len(d["X"]), int), rng, K=16)
    assert abs(yk.mean() - d["q"][:, -1, 0].mean()) < 0.005
    V, e = sod_verify(d, a, "state", rng, .1, .8)
    assert abs(V[d["X"]].mean() - .1) < .01 and abs(V[~d["X"]].mean() - .8) < .01
    V, _ = sod_verify(d, a, "mar", rng)
    pos = d["e"].sum(1) > 0
    assert abs(V[pos].mean() - .8) < .01 and abs(V[~pos].mean() - .2) < .01
