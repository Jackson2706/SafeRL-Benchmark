from pathlib import Path


def test_fidelity_notes_record_episode_cost_scaling():
    fidelity = Path("docs/BASELINE_FIDELITY.md").read_text()
    assert "CPO, PCPO and P3O combine a per-step mean cost-advantage surrogate" in fidelity
    assert "without the discounted occupancy factor" in fidelity
    assert "`paper` (default)" in fidelity
    assert "used the `omnisafe` convention" in fidelity


def test_analysis_labels_distinguish_references_and_matched_controls():
    from saferl.analysis.ecs_development import comparison_label

    for name in ("ppo", "recurrent_ppo", "dqn", "sac"):
        assert "unconstrained reference" in comparison_label(name)
    for name in (
        "robust_shield",
        "robust_shield_prior",
        "robust_shield_direct",
        "robust_shield_rectangular",
    ):
        assert "ECS-RL" in comparison_label(name)
    assert "Zhang et al., RLC 2024" in comparison_label("drc_tabular")


def test_fair_comparison_protocol_discloses_objectives_and_safety_information():
    fairness = Path("docs/FAIR_COMPARISON.md").read_text()
    assert "declared safety domain" in fairness
    assert "per-episode failure probability" in fairness
    assert "cost CVaR and worst-case cost" in fairness
