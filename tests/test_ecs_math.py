import pytest

from saferl.algorithms.proposed.ecs_rl.compositional_inference import (
    InteractionConstraint,
    risk_bounds,
)
from saferl.algorithms.proposed.ecs_rl.decision import classify, spend

LOWER_ORDER = dict(enumerate((0.01, 0.02, 0.03, 0.04, 0.02, 0.03, 0.04)))
EXACT = {mask: (risk, risk) for mask, risk in LOWER_ORDER.items()}


def test_partial_identifiability():
    assert (risk_bounds(EXACT, [7]).lower, risk_bounds(EXACT, [7]).upper) == (0, 1)
    assumption = [InteractionConstraint(7, 0, 0.20, "declared fixture prior")]
    result = risk_bounds(EXACT, [7], assumption)
    assert result.lower == pytest.approx(0.05, abs=2e-6)
    assert result.upper == pytest.approx(0.25, abs=2e-6)
    assert classify({0: 1}, {0: result}, 0.1).unresolved == (0,)
    refined = risk_bounds(EXACT | {7: (0.05, 0.05)}, [7], assumption)
    assert refined.lower >= result.lower and refined.upper <= result.upper
    assert classify({0: 1}, {0: refined}, 0.1).safe == (0,)
    inconsistent = risk_bounds(EXACT | {7: (0.5, 0.5)}, [7], assumption)
    assert inconsistent.status == "model_conflict"
    assert classify({0: 1}, {0: inconsistent}, 1).best is None


def test_sequential_and_equality():
    exact = risk_bounds({0: (0.1, 0.1)}, [0])
    assert classify({0: 1}, {0: exact}, 0.1).best == 0
    assert spend(0.1, exact.upper) == 0
    with pytest.raises(ValueError, match="allowance"):
        spend(0.05, 0.1)


def test_diagnostic_resolves_worlds_and_respects_probe_safety():
    from saferl.algorithms.proposed.ecs_rl.acquisition import Diagnostic, MEASUREMENTS, select_probe
    from saferl.algorithms.proposed.ecs_rl.compositional_inference import RiskBounds

    values = {0: 0.5, 1: 1.0}
    bounds = {0: RiskBounds(0, 0), 1: risk_bounds(EXACT, [7])}
    probe = Diagnostic(2, 1, RiskBounds(0, 0), 1, MEASUREMENTS)

    def update(action, interval):
        return risk_bounds(EXACT, [7], diagnostics=[(7, interval)])

    assert select_probe([probe], values, bounds, 0.1, 0.01, 1, update) == 2
    assert select_probe([probe], values, bounds, 0.1, 0.01, 0, update) is None
    assert select_probe([], values, bounds, 0.1, 0.01, 1, update) is None
    unsafe = Diagnostic(2, 1, RiskBounds(0.2, 0.2), 1, MEASUREMENTS)
    assert select_probe([unsafe], values, bounds, 0.1, 0.01, 1, update) is None
    assert classify(values, bounds | {1: update(1, MEASUREMENTS[0][1])}, 0.1).best == 1
    assert classify(values, bounds | {1: update(1, MEASUREMENTS[2][1])}, 0.1).unsafe == (1,)


def test_solver_failure_cannot_certify(monkeypatch):
    scipy = pytest.importorskip("scipy.optimize")

    def fail(*args, **kwargs):
        raise RuntimeError("simulated solver failure")

    monkeypatch.setattr(scipy, "linprog", fail)
    structural = [InteractionConstraint(7, 0, 0.20, "fixture")]
    bounds = risk_bounds(EXACT, [7], structural)
    assert (bounds.lower, bounds.upper, bounds.status) == (0, 1, "solver_failure")
    assert classify({0: 1}, {0: bounds}, 1).unresolved == (0,)


def test_random_acquisition_keeps_certification_and_budget(monkeypatch):
    from saferl.algorithms.proposed.ecs_rl import acquisition
    from saferl.algorithms.proposed.ecs_rl.compositional_inference import RiskBounds

    monkeypatch.setattr(acquisition, "choice", lambda choices: choices[-1])
    bounds = {0: RiskBounds(0, 0), 1: RiskBounds(0, 1)}
    values = {0: 1, 1: 2}
    good = acquisition.Diagnostic(2, 1, RiskBounds(0, 0), 1, acquisition.MEASUREMENTS)
    risky = acquisition.Diagnostic(3, 1, RiskBounds(0, 0.2), 1, acquisition.MEASUREMENTS)
    expensive = acquisition.Diagnostic(4, 1, RiskBounds(0, 0), 2, acquisition.MEASUREMENTS)

    def no_posterior(action, interval):
        raise AssertionError("Random certified probing must not use VOI")

    assert (
        acquisition.select_probe(
            [good, risky, expensive], values, bounds, 0.1, 0.01, 1, no_posterior, objective="random"
        )
        == 2
    )
