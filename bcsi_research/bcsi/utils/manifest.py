"""Reproducibility manifests: written at the start of every future run (never fabricated after the fact)."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

from bcsi.utils.config import ROOT
from bcsi.utils.hashing import stable_hash

THIRD_PARTY = ROOT / "third_party"
WORK = ROOT / "work"
PROVENANCE = ROOT / "provenance"
# Pinned upstream commits, frozen on 2026-12-05 BEFORE the .git folders were removed (user request). Each repo's
# tracked files were hashed at that commit into provenance/<repo>.sha256; integrity is now checked by file hash.
PINNED = {
    "SCARED": "4d6ac5bdff7e97d55274e8727e4b13b29acebcfa",
    "q-barrier": "622d9b9c6c7a0731f7ee44d6b72873eb38404930",
    "safety-gymnasium": "ae966e511b9927f06b39c727ca5c650136a4e696",
    "FCSRL": "d882b91054d52c7a63a18a21f7db67bbbed82b63",
    "constrained-meta-rl-locomotion": "4696ebf36699a5615e9eb4f3df32f48a26c99029",
}
SAFETY_GYM_SCARED_PIN = "bfa1c945aafcd65a6b568f95d63ed9b2670046ba"


def verify_tree(root: Path, name: str) -> dict:
    """Compare `root` against provenance/<name>.sha256 (files tracked at the pinned commit)."""
    import hashlib
    lst = PROVENANCE / f"{name}.sha256"
    if not root.exists() or not lst.exists():
        return {"checked": False}
    missing, changed, n = [], [], 0
    for line in lst.read_text().splitlines():
        digest, rel = line.split(None, 1); rel = rel.lstrip("*"); n += 1
        f = root / rel
        if not f.exists():
            missing.append(rel)
        elif hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            changed.append(rel)
    return {"checked": True, "files": n, "match": not missing and not changed,
            "missing": missing[:20], "changed": changed[:20]}


def upstream_commits() -> dict:
    out = {}
    for name, pin in PINNED.items():
        out[name] = {"pinned": pin, "third_party": verify_tree(THIRD_PARTY / name, name)}
        if (WORK / name).exists():
            out[name]["work_copy"] = verify_tree(WORK / name, name)    # the copy that actually runs
    out["safety-gymnasium(SCARED install pin)"] = SAFETY_GYM_SCARED_PIN
    return out


def _tree_hash(root: Path) -> str:
    """Hash of the BCSI source tree (the project has no git repository)."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(str(f.relative_to(root)).encode()); h.update(f.read_bytes())
    return h.hexdigest()


def write_manifest(cfg: dict, out_dir, extra: dict | None = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    pkgs = {}
    for mod in ("numpy", "torch", "gymnasium", "safety_gymnasium", "mujoco", "scipy", "yaml"):
        try:
            pkgs[mod] = getattr(__import__(mod), "__version__", "unknown")
        except Exception:
            pkgs[mod] = None
    man = {
        "created_unix": time.time(),
        "config_hash": stable_hash({k: v for k, v in cfg.items() if not k.startswith("_")}),
        "config_source": cfg.get("_source"),
        "seeds": cfg.get("seeds"),
        "python": sys.version, "platform": platform.platform(), "packages": pkgs,
        "bcsi_code_hash": _tree_hash(ROOT / "bcsi"), "upstream": upstream_commits(),
        "status": cfg.get("status"),
        "extra": extra or {},
    }
    p = Path(out_dir) / "manifest.json"
    p.write_text(json.dumps(man, indent=2, default=str))
    return str(p)
