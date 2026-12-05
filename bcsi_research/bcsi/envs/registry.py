"""make_env(cfg) for every track. Construction only; nothing is stepped here."""
from __future__ import annotations

from dataclasses import fields


def _dc(cls, d):
    names = {f.name for f in fields(cls)}
    bad = set(d) - names
    if bad:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(bad)}")
    return cls(**d)


def make_env(env_cfg: dict):
    name = env_cfg["name"]; repo = env_cfg.get("repo", "qbarrier"); base = env_cfg.get("base")
    if name == "SafeDarkRoom":
        from bcsi.envs.standard.darkroom import StandardDarkRoom
        return StandardDarkRoom(base, repo)
    if name in ("SafetyPointGoal", "SafetyCarGoal", "SafetyAnt", "SafetyHalfCheetah"):
        from bcsi.envs.standard.safety_gym import StandardSafetyGym
        robot = {"SafetyPointGoal": "point", "SafetyCarGoal": "car", "SafetyAnt": "ant", "SafetyHalfCheetah": "cheetah"}[name]
        return StandardSafetyGym(robot, repo, base, env_cfg.get("velocity_split", "upstream_code"))
    if name == "BCSI-SafeDarkRoom":
        from bcsi.envs.modified.bcsi_darkroom import BCSIDarkRoom, DarkRoomEvidenceConfig
        return BCSIDarkRoom(_dc(DarkRoomEvidenceConfig, env_cfg.get("evidence", {})), base, repo)
    if name in ("BCSI-SafetyPointGoal", "BCSI-SafetyCarGoal"):
        from bcsi.envs.modified.bcsi_navigation import BCSINavigation, NavigationEvidenceConfig
        robot = "point" if "Point" in name else "car"
        return BCSINavigation(robot, _dc(NavigationEvidenceConfig, env_cfg.get("evidence", {})), repo, base)
    if name.startswith("Synthetic"):
        raise ValueError("synthetic worlds are built by bcsi.experiments (they are not step-wise RL environments)")
    raise KeyError(f"unknown environment {name}")
