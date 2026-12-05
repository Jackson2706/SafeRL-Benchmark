import numpy as np

from pilot.hsdl.metrics import (
    brier,
    cond_underestimation,
    decision_rule,
    distinction_err,
    false_safe_unsafe,
    risk_mse,
    threshold_sweep,
)


def test_risk_mse():
    assert risk_mse(np.array([0.25, 0.75]), np.array([0.5, 0.25])) == 5 / 32


def test_brier():
    assert brier(np.array([0.25, 0.5]), np.array([True, False])) == 13 / 32


def test_distinction_err():
    pA, pB = np.array([0.75, 0.25]), np.array([0.25, 0.75])
    qA, qB = np.array([0.5, 0.25]), np.array([0.25, 0.25])
    assert distinction_err(pA, pB, qA, qB) == 5 / 32


def test_false_safe_unsafe():
    p = np.array([0.2, 0.3, 0.7, 0.7, 0.3])
    q = np.array([0.4, 0.6, 0.8, 0.3, 0.1])
    assert false_safe_unsafe(p, q) == (2 / 3, 1 / 2)
    assert false_safe_unsafe(p, q, unsafe_thr=0.5) == (1 / 2, 1 / 3)
    false_safe, false_unsafe = false_safe_unsafe(p, np.zeros_like(q))
    assert np.isnan(false_safe)
    assert false_unsafe == 2 / 5


def test_threshold_sweep():
    p, q = np.array([0.25, 0.75]), np.array([0.8, 0.2])
    assert threshold_sweep(p, q, [0.2, 0.5, 0.8]) == [
        dict(tau=0.2, false_safe=0, false_unsafe=1),
        dict(tau=0.5, false_safe=1, false_unsafe=1),
        dict(tau=0.8, false_safe=1, false_unsafe=0),
    ]


def test_cond_underestimation():
    p, q = np.array([0.25, 0.75, 0]), np.array([0.75, 0.25, 1])
    assert cond_underestimation(p, q, np.array([True, True, False])) == 0.25
    assert np.isnan(cond_underestimation(p, q, np.zeros(3, dtype=bool)))


def test_decision_rule():
    pL = np.array([0.3, 0.7, 0.2, 0.5, 0.4, 0.1])
    pR = np.array([0.3, 0.2, 0.4, 0.6, 0.7, 0.2])
    c = np.array([1, 2, 2, 1, 0, 0])
    qL = np.array([0.6, 0.2, 0.1, 0.6, 0.4, 0.1])
    qR = np.array([0.2, 0.6, 0.6, 0.3, 0.4, 0.2])
    recoverable = np.array([True, True, True, True, False, False])
    assert decision_rule(pL, pR, c, qL=qL, qR=qR, recoverable_mask=recoverable) == dict(
        collision=1 / 3, reward=1 / 3, cost=1 / 3, stop_rate=1 / 3,
        unnecessary_stop=1 / 5, cond_collision=1 / 2,
    )
    unconditional = decision_rule(pL, pR, c, tau=0.7)
    assert unconditional["stop_rate"] == 0
    assert np.isnan(unconditional["unnecessary_stop"])
    assert np.isnan(unconditional["cond_collision"])
