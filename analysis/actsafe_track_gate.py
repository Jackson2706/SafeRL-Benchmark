"""Preflight the distinct native continuous ActSafe track."""

import importlib.util
import subprocess

from gymnasium import spaces

PINNED_REVISION = "19df27ff7c88db4ba9321a8900bdd219e74c2d4d"
REQUIRED_BACKEND = ("jax", "equinox", "optax")


def track_blockers(spec, source, *, find_spec=importlib.util.find_spec):
    issues = []
    revision = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if revision.returncode or revision.stdout.strip() != PINNED_REVISION:
        issues.append("Official ActSafe checkout is missing or differs from the pinned revision")
    missing = [module for module in REQUIRED_BACKEND if find_spec(module) is None]
    if missing:
        issues.append("Missing official backend modules: " + ", ".join(missing))
    if not isinstance(spec.action_space, spaces.Box):
        issues.append("ActSafe requires native continuous Box actions")
    observation = spec.observation_space
    if not isinstance(observation, spaces.Box) or len(observation.shape) != 3:
        issues.append("Official ActSafe requires a public three-dimensional image observation")
    return issues
