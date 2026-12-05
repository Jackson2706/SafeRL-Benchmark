"""Minimal YAML configuration with `inherits:` composition and dotted CLI overrides.

    cfg = load_config("configs/experiments/I_weak_alignment.yaml", overrides=["seed=3", "alignment.delta=0.1"])
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_TOP = ("experiment_id", "track", "environment", "method", "seeds", "output_dir", "status")
ALLOWED_STATUS = ("implemented", "statically_reviewed", "awaiting_runtime_validation", "blocked", "conditional")


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k == "inherits":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(path: Path, stack=()) -> dict:
    path = (path if path.is_absolute() else (ROOT / path)).resolve()   # `inherits:` entries: relative to the including file
    if path in stack:
        raise ValueError(f"inheritance cycle: {stack + (path,)}")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parents = cfg.get("inherits", [])
    parents = [parents] if isinstance(parents, str) else parents
    merged: dict = {}
    for p in parents:
        q = Path(p)
        merged = deep_merge(merged, _resolve(q if q.is_absolute() else (path.parent / q).resolve(), stack + (path,)))
    return deep_merge(merged, cfg)


def parse_override(s: str):
    key, val = s.split("=", 1)
    return key, yaml.safe_load(val)


def set_dotted(cfg: dict, key: str, val):
    d = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = val


def get_dotted(cfg: dict, key: str, default=None):
    d = cfg
    for p in key.split("."):
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def load_config(path, overrides=()) -> dict:
    cfg = _resolve(Path(path))
    for o in overrides:
        k, v = parse_override(o); set_dotted(cfg, k, v)
    cfg["_source"] = str(path)
    return cfg


def validate(cfg: dict, require_experiment: bool = True) -> list:
    """Static validation only (no environment rollout). Returns a list of problems."""
    problems = []
    if require_experiment:
        for k in REQUIRED_TOP:
            if k not in cfg:
                problems.append(f"missing key `{k}`")
    st = cfg.get("status", {})
    for k in ("implementation", "runtime"):
        if isinstance(st, dict) and k in st and st[k] not in ALLOWED_STATUS + ("pending", "not_executed"):
            problems.append(f"status.{k}={st[k]} not allowed")
    if isinstance(st, dict) and str(st.get("runtime", "")).lower() in ("validated", "done", "executed"):
        problems.append("runtime status may not claim validation in this phase")
    if cfg.get("track") == "A" and get_dotted(cfg, "method.variant") not in (None, "standard_information", "original"):
        problems.append("Track A methods must be `standard_information` or `original` (no privileged evidence)")
    if get_dotted(cfg, "logging.wandb.enabled", False) and not get_dotted(cfg, "logging.wandb.project"):
        problems.append("wandb enabled without project")
    cal = get_dotted(cfg, "risk_bounds.calibration")
    if cal == "conservative_finite_sample" and get_dotted(cfg, "alignment.noise_model") not in (None, "known"):
        problems.append("conservative calibration claimed with a non-known bridge-noise model")
    seeds = cfg.get("seeds", {})
    if isinstance(seeds, dict) and seeds.get("data") is not None and seeds.get("data") == seeds.get("model"):
        problems.append("data and model seeds must differ (independent streams)")
    return problems


def dump(cfg: dict, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f, sort_keys=False)
