from bcsi.policy.safety_filter import FilterConfig, classify, decide
from bcsi.records import RiskEstimate


def E(a, lo, hi):
    return RiskEstimate(a, (lo + hi) / 2, lo, hi, "conservative_finite_sample")


def test_classify():
    assert classify(E(0, .0, .2), .3) == "admitted"
    assert classify(E(0, .4, .9), .3) == "rejected"
    assert classify(E(0, .1, .5), .3) == "unresolved"


def test_prefers_policy_among_admitted():
    d = decide([E(0, 0, .1), E(1, 0, .2)], {0: 0.0, 1: 1.0}, FilterConfig(tau=.3))
    assert d.action == 1 and d.status == "admitted"


def test_fallback_must_itself_be_admitted():
    d = decide([E(0, .1, .9), E(9, .1, .8)], {0: 1.0}, FilterConfig(tau=.3, fallback_actions=(9,), on_none="halt"))
    assert d.status == "no_supported_safe_action" and d.action is None


def test_point_only_ablation_ignores_width():
    d = decide([E(0, 0.0, 0.9)], {0: 1.0}, FilterConfig(tau=.5, use_point_only=True))
    assert d.status == "admitted"
