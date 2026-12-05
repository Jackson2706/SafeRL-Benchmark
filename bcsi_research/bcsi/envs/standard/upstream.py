"""Import helper for upstream repositories. ONE Python environment (`bcsi`, scripts/setup_envs.sh) serves every
upstream; code is imported from the writable work/ copies (third_party/ stays read-only). SCARED and Q-Barrier each
ship a modified `amago` and a top-level `envs` package, so one process may use only one of them."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "work"
REPOS = {"scared": ROOT / "SCARED", "qbarrier": ROOT / "q-barrier"}
_ACTIVE: dict = {}


@contextmanager
def upstream_path(repo: str):
    """Put one upstream repo first on sys.path. Refuses to mix two repos' `envs` packages in one process
    (both define a top-level `envs` package and global safety-gymnasium patches)."""
    if repo not in REPOS:
        raise KeyError(repo)
    other = [r for r in _ACTIVE if r != repo]
    if other:
        raise RuntimeError(f"upstream {other[0]} already imported in this process; run {repo} in a separate process")
    if not REPOS[repo].exists():
        raise FileNotFoundError(f"{REPOS[repo]} missing: run scripts/setup_envs.sh (creates work/ copies)")
    ps = [str(REPOS[repo]), str(REPOS[repo] / "amago")]          # repo's own envs/ and its own amago
    sys.path[:0] = ps; _ACTIVE[repo] = True
    try:
        yield REPOS[repo]
    finally:
        for p in ps:
            if p in sys.path:
                sys.path.remove(p)
