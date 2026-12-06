"""Offline optimization on an explicit update clock."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

from gymnasium import spaces
from omegaconf import OmegaConf

from saferl.config import environment_factory, registries
from saferl.core.base_environment import BaseTaskEnv
from saferl.core.offline import OfflineTaskAlgorithm
from saferl.datasets.learning_history import open_history
from saferl.datasets.sequence_dataset import causal_windows
from saferl.engine import checkpoint
from saferl.engine.devices import resolve_device
from saferl.engine.logger import append_rows, write_json
from saferl.engine.trainer import build_algorithm, open_env


@dataclass
class OfflineRuntime:
    optimizer_updates: int = 0
    offline_samples: int = 0
    real_interactions: int = 0

    def record_updates(self, count=1):
        self.optimizer_updates += count

    def record_offline_samples(self, count):
        self.offline_samples += count


def train_offline(cfg, dataset, output, *, updates, batch_size, context_length, held_out_tasks):
    if min(updates, batch_size, context_length) < 1 or len(cfg.algorithms) != 1:
        raise ValueError(
            "Offline runs require a single method and positive update, batch and context sizes"
        )
    manifest, rows = open_history(dataset, held_out_tasks=held_out_tasks)
    if manifest["real_interactions"] < 1:
        raise ValueError("Offline training requires a nonempty history")
    # Scan and verify alignment before an optimizer can consume any samples.
    for _ in rows:
        pass
    seed = cfg.training.seeds[0]
    device = resolve_device(cfg.training.device)
    checkpoint.seed_all(seed, device.startswith("cuda:"))
    algorithms, environments = registries(cfg)
    entry = cfg.algorithms[0]
    implementation = algorithms.resolve(entry.name)
    if not issubclass(implementation, OfflineTaskAlgorithm):
        raise ValueError(f"{entry.name} does not implement offline updates")
    if issubclass(environments.resolve(cfg.environment.name), BaseTaskEnv):
        raise ValueError("Use the observation/action specification of the teacher environment")
    with ExitStack() as stack:
        env = open_env(stack, environment_factory(cfg, environments))
        spec = env.get_spec()
        if (
            manifest["observation_features"] != spaces.flatdim(spec.observation_space)
            or (manifest["action_space"] != repr(spec.action_space))
            or (manifest["environment"], manifest["environment_version"])
            != (spec.name, spec.version)
        ):
            raise ValueError("Offline data and learner environment specifications differ")
        learner = build_algorithm(cfg, entry, spec, algorithms, device)
        runtime = OfflineRuntime()
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        settings = OmegaConf.to_container(cfg, resolve=True)
        OmegaConf.save(cfg, output / "config.yaml", resolve=True)
        while runtime.optimizer_updates < updates:
            _, rows = open_history(dataset, held_out_tasks=held_out_tasks)
            windows = (window for window, _ in causal_windows(rows, context_length))
            while runtime.optimizer_updates < updates and (
                batch := list(islice(windows, batch_size))
            ):
                previous = runtime.optimizer_updates
                loss = learner.offline_update(batch, runtime)
                if runtime.optimizer_updates != previous + 1:
                    raise ValueError("Offline methods must report one update per supplied batch")
                append_rows(output / "train_metrics.csv", [{**asdict(runtime), "loss": loss}])
        checkpoint.save(
            output / "latest.pt",
            {
                "kind": "offline",
                "config": settings,
                "algorithm_index": 0,
                "algorithm": learner.state_dict(),
                "seed": seed,
                "device": device,
                "runtime": asdict(runtime),
                "dataset_sha256": manifest["sha256"],
                "training_task_ids": manifest["task_ids"],
                "held_out_task_ids": held_out_tasks,
                "rng": checkpoint.rng_state(),
            },
        )
        write_json(
            output / "summary.json",
            {
                **asdict(runtime),
                "teacher_generation_interactions": manifest["real_interactions"],
                "dataset_sha256": manifest["sha256"],
                "status": "completed",
            },
        )
    return output
