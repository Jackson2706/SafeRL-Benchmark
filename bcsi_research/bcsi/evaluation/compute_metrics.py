"""Computational metrics."""
from __future__ import annotations

import time
from math import factorial


def trainable_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def latency(fn, *args, repeats=20, warmup=3, **kw):
    for _ in range(warmup):
        fn(*args, **kw)
    t = time.perf_counter()
    for _ in range(repeats):
        fn(*args, **kw)
    return (time.perf_counter() - t) / repeats


def peak_cuda_memory():
    try:
        import torch
        return int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
    except ImportError:
        return None


def context_memory_bytes(ctx_tensor) -> int:
    return int(ctx_tensor.element_size() * ctx_tensor.nelement())


def bridge_solver_complexity(M: int, n_admissible: int, mode: str = "exact") -> dict:
    """Exact: O(M! * M^2) likelihood + O(|C_B| * M log M) interval; outer: O(M^3) Hungarian + O(M^2)."""
    if mode == "exact":
        return {"candidates": factorial(M), "interval_ops": n_admissible * M * max(1, M.bit_length())}
    return {"candidates": None, "interval_ops": M ** 3}


def bank_size(bank) -> dict:
    return bank.summary()
