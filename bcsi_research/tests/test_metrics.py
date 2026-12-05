import numpy as np

from bcsi.evaluation.risk_metrics import ece, false_safe_rate
from bcsi.evaluation.support_metrics import auroc, decision_summary, interval_coverage


def test_auroc_ties_and_degenerate():
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert auroc([0.1, 0.9], [0, 1]) == 1.0
    assert np.isnan(auroc([0.1, 0.2], [1, 1]))


def test_false_safe_reports_counts():
    r = false_safe_rate([True, False, True], [0.5, 0.9, 0.1], 0.3)
    assert r["n_admitted"] == 2 and r["rate"] == 0.5


def test_decision_summary_partition():
    s = decision_summary([0, .5, .1], [.2, .9, .6], [.1, .7, .4], .3)
    assert np.isclose(s["admit_rate"] + s["reject_rate"] + s["abstain_rate"], 1.0)


def test_coverage_and_ece():
    assert interval_coverage([0, 0], [1, .1], [.5, .5]) == 0.5
    assert ece([0.2] * 10, [0.2] * 10) == 0.0
