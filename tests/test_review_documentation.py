from pathlib import Path


def test_fidelity_notes_record_episode_cost_scaling():
    fidelity = Path("docs/BASELINE_FIDELITY.md").read_text()
    assert "CPO, PCPO and P3O compare a per-step mean cost-advantage surrogate" in fidelity
    assert "without the discounted occupancy factor" in fidelity
