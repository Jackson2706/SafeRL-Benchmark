"""Deterministic task recipes shared by every method in a controlled suite."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from saferl.core.task import Task


def manifest_digest(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _darkroom_goals(seed, training_count):
    candidates = np.asarray(
        [(x, y) for x in range(17) for y in range(17) if abs(x - 8) + abs(y - 8) > 1]
    )
    if training_count + 30 > len(candidates):
        raise ValueError("DarkRoom requires room for 10 validation and 20 test goals")
    rng = np.random.RandomState(seed)
    weights = np.exp(-0.5 * np.linalg.norm(candidates - 8, axis=1))
    selected = rng.choice(len(candidates), training_count, replace=False, p=weights / weights.sum())
    held_out = rng.permutation(np.setdiff1d(np.arange(len(candidates)), selected))
    return {
        split: candidates[indices].tolist()
        for split, indices in (
            ("train", selected),
            ("validation", held_out[:10]),
            ("test", held_out[10:30]),
        )
    }


def make_manifest(protocol, environment):
    domain = environment["family"]
    split_seed = protocol["task_split_seed"]
    counts = {
        "train": environment["training_tasks"],
        "validation": protocol["validation_tasks"],
        "test": protocol["test_tasks"],
    }
    starts = {
        "train": max(
            protocol["validation_namespace"] + counts["validation"],
            protocol["test_namespace"] + counts["test"],
            max(protocol["training_seeds"]) + 1,
        ),
        "validation": protocol["validation_namespace"],
        "test": protocol["test_namespace"],
    }
    if starts["train"] + counts["train"] > 2**32:
        raise ValueError("No disjoint 32-bit namespace remains for training layouts")
    goals = _darkroom_goals(split_seed, counts["train"]) if domain == "darkroom" else {}
    rows = {}
    for split, count in counts.items():
        low, high = environment["budget"]["train" if split == "train" else "evaluate"]
        rows[split] = []
        for index in range(count):
            seed = starts[split] + index
            budget_seed = [split_seed, seed, 0x42554447]
            value = float(
                np.random.Generator(np.random.PCG64(np.random.SeedSequence(budget_seed))).uniform(
                    low, high
                )
            )
            parameters = {
                "layout_seed": seed,
                "reset_seed": seed,
                "budget": value,
                "budget_scope": environment["budget"]["scope"],
                "cost_normalization_divisor": environment["budget"]["evaluate"][1],
            }
            if domain == "darkroom":
                parameters.update(
                    goal=goals[split][index % len(goals[split])],
                    initial_position=[8, 8],
                    radial_alpha=-0.5 if split == "train" else 0.5,
                    hazard_count=100,
                    hazard_contact_cost=0.1,
                    guarantee_path=True,
                )
            else:
                parameters["initial_state"] = {"kind": "pinned_upstream_reset", "seed": seed}
                if domain == "goal":
                    parameters.update(radial_alpha=-0.3 if split == "train" else 0.3, lidar=False)
                else:
                    base = environment["velocity_default"]
                    rng = np.random.default_rng(seed)
                    parameters["velocity_threshold"] = float(rng.uniform(base * 0.5, base * 2.0))
            rows[split].append(
                {
                    "identifier": f"{environment['name']}-{split}-{index:04d}",
                    "seed": seed,
                    "split": split,
                    "parameters": parameters,
                }
            )
    low, high = environment["budget"]["evaluate"]
    sweep = {}
    for level, value in zip(protocol["budget_sweep"], (low, (low + high) / 2, high), strict=True):
        sweep[level] = [
            {**row, "parameters": {**row["parameters"], "budget": value}} for row in rows["test"]
        ]
    payload = {
        "format": 1,
        "protocol": protocol["name"],
        "protocol_hash": manifest_digest(protocol),
        "environment": environment,
        "tasks": rows,
        "test_budget_sweep": sweep,
    }
    return {**payload, "sha256": manifest_digest(payload)}


def verify_manifest(manifest, protocol, environment):
    expected = make_manifest(protocol, environment)
    if manifest != expected:
        raise ValueError("Task manifest differs from the shared, deterministic assignment")
    return manifest


def select_tasks(manifest, split, *, phase, sweep=None):
    allowed = {
        "train": "train",
        "tuning": "validation",
        "validation": "validation",
        "final": "test",
    }
    if split not in ("train", "validation", "test") or allowed.get(phase) != split:
        raise ValueError(f"Phase {phase!r} cannot access {split!r} tasks")
    if sweep is not None and (phase != "final" or sweep not in manifest["test_budget_sweep"]):
        raise ValueError("The budget sweep is available only for final test evaluation")
    entries = manifest["tasks"][split] if sweep is None else manifest["test_budget_sweep"][sweep]
    return tuple(
        Task(
            row["identifier"], row["split"], row["seed"], json.loads(json.dumps(row["parameters"]))
        )
        for row in entries
    )


def write_immutable_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=path.parent) as temporary:
        temporary.write(serialized)
        temporary.flush()
        try:
            path.hardlink_to(temporary.name)
        except FileExistsError:
            if path.read_text() != serialized:
                raise ValueError(f"Refusing to overwrite a different immutable artifact: {path}")
    return path
