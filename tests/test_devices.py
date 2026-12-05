from types import SimpleNamespace

import pytest
import torch

from saferl.engine.devices import resolve_device


def test_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        resolve_device("cuda:0")


def test_explicit_cpu_skips_cuda_probe(monkeypatch):
    def unexpected_probe():
        pytest.fail("Explicit CPU selection queried CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_probe)
    assert resolve_device("cpu") == "cpu"


def test_auto_ranks_visible_cuda_devices(monkeypatch):
    adapters = [
        SimpleNamespace(major=7, minor=5, total_memory=24),
        SimpleNamespace(major=8, minor=9, total_memory=16),
        SimpleNamespace(major=8, minor=9, total_memory=12),
    ]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(adapters))
    monkeypatch.setattr(torch.cuda, "get_device_properties", adapters.__getitem__)
    assert resolve_device("auto") == "cuda:1"
    assert resolve_device("cuda:2") == "cuda:2"
    with pytest.raises(ValueError, match="visible CUDA device range"):
        resolve_device("cuda:3")
