"""All runnable configs pass static validation (no environment is constructed)."""
from pathlib import Path

import pytest

from bcsi.utils.config import load_config, validate

ROOT = Path(__file__).resolve().parents[1]
FILES = [p for p in (ROOT / "configs").rglob("*.yaml")
         if p.parent.name not in ("environments", "methods") and p.name not in ("base.yaml", "registry.yaml")]


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_config_valid(path):
    assert validate(load_config(path)) == []


def test_dry_run_plan_has_no_side_effects(tmp_path, monkeypatch):
    from bcsi.experiments.runner import main
    monkeypatch.chdir(tmp_path)
    assert main(["--config", str(ROOT / "configs/experiments/I_weak_alignment.yaml")]) == 0
    assert list(tmp_path.iterdir()) == []
