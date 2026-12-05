"""Tests are WRITTEN BUT NOT EXECUTED in the implementation phase (runtime status: pending).
Run later with:  PYTHONPATH=. python -m pytest -q tests  (integration tests need the upstream venvs: -m integration)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: needs upstream venvs / MuJoCo (not unit)")


@pytest.fixture
def rng():
    return np.random.default_rng(0)
