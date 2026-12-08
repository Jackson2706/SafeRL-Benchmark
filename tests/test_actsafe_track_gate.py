from types import SimpleNamespace

from gymnasium import spaces

from saferl.analysis.actsafe_track_gate import PINNED_REVISION, track_blockers


def test_actsafe_gate_reports_all_missing_track_prerequisites(tmp_path, monkeypatch):
    import saferl.analysis.actsafe_track_gate as gate

    monkeypatch.setattr(
        gate.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=PINNED_REVISION + "\n"),
    )
    finite = SimpleNamespace(
        action_space=spaces.Discrete(3), observation_space=spaces.Box(0, 1, (8,))
    )
    assert track_blockers(finite, tmp_path, find_spec=lambda _: None) == [
        "Missing official backend modules: jax, equinox, optax",
        "ActSafe requires native continuous Box actions",
        "Official ActSafe requires a public three-dimensional image observation",
    ]
