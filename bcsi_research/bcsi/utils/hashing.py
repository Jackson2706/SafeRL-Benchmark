"""Hashes used to certify frozen state during controlled Phase II."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager

import numpy as np


def _update(h, obj):
    if obj is None:
        h.update(b"None")
    elif isinstance(obj, np.ndarray):
        h.update(str(obj.dtype).encode()); h.update(str(obj.shape).encode()); h.update(np.ascontiguousarray(obj).tobytes())
    elif hasattr(obj, "detach"):                         # torch tensor
        _update(h, obj.detach().cpu().numpy())
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            h.update(str(k).encode()); _update(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(f"seq{len(obj)}".encode())
        for x in obj:
            _update(h, x)
    elif hasattr(obj, "__dict__"):
        _update(h, vars(obj))
    else:
        h.update(json.dumps(obj, default=str, sort_keys=True).encode())


def stable_hash(obj) -> str:
    h = hashlib.sha256(); _update(h, obj); return h.hexdigest()


def param_hash(module) -> str:
    """Hash of every parameter AND buffer (prototype coordinates are buffers or parameters)."""
    return stable_hash({k: v for k, v in module.state_dict().items()})


class FrozenStateViolation(RuntimeError):
    pass


@contextmanager
def FrozenGuard(modules: dict, frozen_bank_parts: dict):
    """Assert that the named modules and bank collections are bit-identical before and after the block.

    modules: name -> torch.nn.Module (or object with state_dict)
    frozen_bank_parts: name -> hashable collection (e.g. bank.K_I)
    """
    before_m = {k: param_hash(m) for k, m in modules.items()}
    before_b = {k: stable_hash(v) for k, v in frozen_bank_parts.items()}
    grad_flags = {}
    for k, m in modules.items():
        if hasattr(m, "parameters"):
            grad_flags[k] = [p.requires_grad for p in m.parameters()]
            for p in m.parameters():
                p.requires_grad_(False)
    try:
        yield
    finally:
        for k, m in modules.items():
            if k in grad_flags:
                for p, f in zip(m.parameters(), grad_flags[k]):
                    p.requires_grad_(f)
    after_m = {k: param_hash(m) for k, m in modules.items()}
    after_b = {k: stable_hash(v) for k, v in frozen_bank_parts.items()}
    bad = [k for k in before_m if before_m[k] != after_m[k]] + [k for k in before_b if before_b[k] != after_b[k]]
    if bad:
        raise FrozenStateViolation(f"frozen components changed during Phase II: {bad}")
