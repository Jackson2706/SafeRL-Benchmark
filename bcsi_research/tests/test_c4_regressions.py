"""Regression tests for Codex C4 findings (written, not executed)."""
import numpy as np
import pytest

from bcsi.experiments.runner import check_dispatch
from bcsi.utils.config import ROOT, load_config


def test_o1_zero_budget_is_flat():
    from bcsi.oracles import o1_known_interface as O1
    m = O1.grid_posterior_mean_rate(0, 0, 0.1)          # N = 0 crashed after C3 (float has no .max())
    assert np.all(np.isfinite(np.asarray(m, float)))


@pytest.mark.parametrize("rel", ["configs/ablations/A4_no_mechanism_decomposition.yaml",
                                 "configs/ablations/diagnostics/D_oracle_alignment.yaml"])
def test_conditional_configs_are_refused(rel):
    assert any("conditional" in p for p in check_dispatch(load_config(str(ROOT / rel), [])))


def test_runnable_H_params_match_schema():
    cfg = load_config(str(ROOT / "configs/experiments/H_trackB_darkroom.yaml"), [])
    assert check_dispatch(cfg) == []


def test_evidence_matched_shim_has_outer_id():
    from bcsi.baselines.primary.evidence_matched import _PrebuiltBase
    assert hasattr(_PrebuiltBase, "__init__")
    import inspect
    assert "outer_episode_id" in inspect.getsource(_PrebuiltBase)


def test_scared_em_command_disables_wandb():
    from bcsi.baselines.primary.upstream_launch import build_evidence_matched
    cmd = build_evidence_matched("SCARED", "BCSI-SafetyPointGoal", "configs/environments/bcsi_pointgoal.yaml", "x", 0, "runs/x")
    assert "use_wandb=false" in cmd["argv"]
