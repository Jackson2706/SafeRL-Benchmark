"""Portable, streaming training histories collected from the counted runtime."""

import hashlib
import json
from pathlib import Path

import numpy as np
from gymnasium import spaces


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class LearningHistoryWriter:
    def __init__(self, stream, spec, task_id, teacher, seed):
        self.stream, self.spec = stream, spec
        self.task_id, self.teacher, self.seed = task_id, teacher, seed
        self.episode = self.timestep = 0

    def __call__(self, transition, step, optimizer_updates):
        row = {
            "task_id": self.task_id,
            "teacher": self.teacher,
            "teacher_seed": self.seed,
            "teacher_step": step,
            "teacher_updates": optimizer_updates,
            "episode": self.episode,
            "timestep": self.timestep,
            "observation": spaces.flatten(
                self.spec.observation_space, transition.observation
            ).tolist(),
            "action": np.asarray(transition.action).tolist(),
            "reward": transition.reward,
            "cost": transition.cost,
            "next_observation": spaces.flatten(
                self.spec.observation_space, transition.next_observation
            ).tolist(),
            "terminated": transition.terminated,
            "truncated": transition.truncated,
        }
        self.stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        if transition.terminated or transition.truncated:
            self.episode += 1
            self.timestep = 0
        else:
            self.timestep += 1


def validate_task_sets(training, held_out):
    if (
        not training
        or not held_out
        or len(set(training)) != len(training)
        or (len(set(held_out)) != len(held_out))
    ):
        raise ValueError("Training and held-out task IDs must be nonempty and unique")
    if overlap := set(training) & set(held_out):
        raise ValueError(f"Task split overlap: {sorted(overlap)}")


def open_history(root, *, held_out_tasks):
    """Validate the manifest before yielding ordered rows from one independent history."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["format"] != 1 or manifest["split"] != "train":
        raise ValueError("Expected a version 1 training history")
    validate_task_sets(manifest["task_ids"], held_out_tasks)
    path = root / "transitions.jsonl"
    if file_sha256(path) != manifest["sha256"]:
        raise ValueError("Training history SHA-256 mismatch")

    def rows():
        count = 0
        episode = timestep = 0
        with path.open() as stream:
            for count, line in enumerate(stream, 1):
                record = json.loads(line)
                if (
                    record["teacher_step"] != count
                    or record["teacher_seed"] != manifest["seed"]
                    or record["teacher"] != manifest["teacher"]
                    or record["task_id"] not in manifest["task_ids"]
                    or (record["episode"], record["timestep"]) != (episode, timestep)
                ):
                    raise ValueError(f"Invalid learning history order at line {count}")
                yield record
                if record["terminated"] or record["truncated"]:
                    episode, timestep = episode + 1, 0
                else:
                    timestep += 1
        if count != manifest["real_interactions"]:
            raise ValueError("History length differs from the manifest")

    return manifest, rows()
