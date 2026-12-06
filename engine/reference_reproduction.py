"""Preflight and run the author checkpoint evaluator in its isolated interpreter."""

import json
import os
import shutil
import subprocess
from pathlib import Path

from saferl.datasets.learning_history import file_sha256
from saferl.engine.logger import write_json
from saferl.environments.reference_tasks import Q_BARRIER_REVISION, reference_checkout

SCARED_REVISION = "4d6ac5bdff7e97d55274e8727e4b13b29acebcfa"

PRESETS = {
    "safe_darkroom": (
        "darkroom",
        "DarkRoomHard-v0",
        "test_crl2_darkroom.py",
        "007631e1a1c895204fc3273e8ea4cc71c2e244c7de9ea85ca5e432d64243558f",
    ),
    "safe_dark_mujoco_point": (
        "point",
        "SafetyPointGoal1-v0",
        "test_crl2_mujoco.py",
        "eb7ee0998499d4b0231e386b9d4f3777f1413a211b3f4ec1cca3cbd1dcb0b025",
    ),
    "safe_dark_mujoco_car": (
        "car",
        "SafetyCarGoal1-v0",
        "test_crl2_mujoco.py",
        "3c4d49ea6184c515ccc02277c850056c0461f1e1044df5dd860293386eb9c5f5",
    ),
    "safe_velocity_half_cheetah": (
        "cheetah",
        "SafetyHalfCheetahVelocity-v1",
        "test_crl2_mujoco.py",
        "16322f0d6196025227010041f5100369895828e805483b07c940b0ca98281074",
    ),
    "safe_velocity_ant": (
        "ant",
        "SafetyAntVelocity-v1",
        "test_crl2_mujoco.py",
        "9c47320f848cf19bccbb0729997429c387bf49deab83fd315d52e28f665db05f",
    ),
}
METHOD_BLOCKERS = {
    "scared": "External evaluator accepts matching user-supplied weights; no matching Figure 1 policy release verified.",
    "safe_ad": "Exact source, teacher histories, task-aligned checkpoints and full configuration unavailable.",
    "maml_penalty": "Published experiment source and checkpoint mapping for these five variants unavailable.",
    "safe_meta": "Published experiment source and checkpoint mapping for these five variants unavailable.",
}


def matrix_status():
    return [
        {
            "method": method,
            "environment": name,
            "reference_id": entry[1],
            "status": "released checkpoint; external preflight required"
            if method == "q_barrier"
            else METHOD_BLOCKERS[method],
        }
        for name, entry in PRESETS.items()
        for method in ("q_barrier", *METHOD_BLOCKERS)
    ]


def official_checkpoint(checkout, environment, interpreter, output, *, dry_run, smoke=False):
    if environment not in PRESETS:
        raise ValueError(f"Select a reference environment from {sorted(PRESETS)}")
    root = reference_checkout(checkout)
    preset, env_id, script, expected = PRESETS[environment]
    assets = [
        root / path for path in (script, f"pretrained/{preset}.yaml", f"pretrained/{preset}.pt")
    ]
    missing = [str(path) for path in assets if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Reference evaluation is missing assets: {missing}")
    if file_sha256(assets[2]) != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {assets[2]}")
    python, process_env, versions = _reference_python(root, interpreter)
    output = Path(output).resolve()
    command = [
        str(python),
        script,
        "--config-path",
        "pretrained",
        "--config-name",
        preset,
        f"ckpt_base_dir={json.dumps(str(output))}",
    ]
    if smoke:
        budget = 2000 if preset in ("ant", "cheetah") else 1500
        command.extend(
            ["num_test_goals=1", f"val_timesteps_per_epoch={budget}", "save_metrics=false"]
        )
        process_env["CUDA_VISIBLE_DEVICES"] = ""
        process_env["OMP_NUM_THREADS"] = "1"
    provenance = {
        "source": "official_checkpoints",
        "profile": "cpu_smoke" if smoke else "released_preset",
        "revision": Q_BARRIER_REVISION,
        "method": "q_barrier",
        "environment": environment,
        "reference_id": env_id,
        "checkout": str(root),
        "command": command,
        "sha256": expected,
        "interpreter_versions": versions,
        "accounting": "upstream evaluator; separate from native adaptation runs",
    }
    return _execute_reference(
        root, output, f"{preset}_reference_run.json", process_env, provenance, dry_run
    )


def _reference_python(root, interpreter):
    python = Path(interpreter).expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError(f"Reference Python interpreter is missing: {python}")
    process_env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    process_env["WANDB_MODE"] = "disabled"
    probe = subprocess.run(
        [
            str(python),
            "-c",
            "import torch, gymnasium, hydra, amago, safety_gymnasium; "
            "print(torch.__version__, gymnasium.__version__)",
        ],
        cwd=root,
        env=process_env,
        text=True,
        capture_output=True,
    )
    if probe.returncode:
        raise ValueError(f"Reference dependency preflight failed: {probe.stderr.strip()}")
    return python, process_env, probe.stdout.strip()


def scared_checkpoint(checkout, environment, interpreter, output, *, weights, epoch, dry_run):
    if environment not in PRESETS or epoch is None or epoch < 0 or not weights:
        raise ValueError(
            "SCARED requires a reference environment, --weights and a nonnegative --epoch"
        )
    root = reference_checkout(checkout, SCARED_REVISION)
    preset, env_id, script, _ = PRESETS[environment]
    source = Path(weights).expanduser().resolve(strict=True)
    python, process_env, versions = _reference_python(root, interpreter)
    output = Path(output).resolve()
    run_name = f"scared_{preset}_epoch_{epoch}"
    target = output / run_name / "ckpts/policy_weights" / f"policy_epoch_{epoch}.pt"
    command = [
        str(python),
        script,
        f"run_name={run_name}",
        f"load_checkpoint_epoch={epoch}",
        f"ckpt_base_dir={json.dumps(str(output))}",
    ]
    if preset != "darkroom":
        command.extend([f"env_name={env_id}", "+no_video=true"])
    if preset in ("ant", "cheetah"):
        command.extend(["--config-name", "test_crl2_velocity_config"])
    provenance = {
        "source": "user_supplied_reference_checkpoint",
        "revision": SCARED_REVISION,
        "method": "scared",
        "environment": environment,
        "reference_id": env_id,
        "checkout": str(root),
        "command": command,
        "sha256": file_sha256(source),
        "checkpoint_source": str(source),
        "interpreter_versions": versions,
        "accounting": "upstream evaluator",
    }
    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source, target)
    return _execute_reference(
        root, output, f"{run_name}_reference_run.json", process_env, provenance, dry_run
    )


def _execute_reference(root, output, name, process_env, provenance, dry_run):
    if dry_run:
        return provenance
    output.mkdir(parents=True, exist_ok=True)
    provenance["status"] = "running"
    manifest = output / name
    write_json(manifest, provenance)
    try:
        subprocess.run(provenance["command"], cwd=root, env=process_env, check=True)
    except subprocess.CalledProcessError as error:
        provenance["status"] = "failed"
        raise ValueError(f"Reference evaluator exited with code {error.returncode}") from error
    except KeyboardInterrupt:
        provenance["status"] = "interrupted"
        raise
    else:
        provenance["status"] = "completed"
    finally:
        write_json(manifest, provenance)
    return provenance
