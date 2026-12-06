"""Keep checkpoint progress and videos current while a finite simulator queue runs."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

from saferl.analysis.ecs_progress import FOLDERS, update
from saferl.engine.logger import write_json


def watch(root, worker_pid, delay=30, hours=4, process=None):
    root = Path(root)
    limit = monotonic() + hours * 3600
    while monotonic() < limit:
        update(root)
        candidates = [(name, FOLDERS[name]) for name in ("darkroom", "point", "car", "halfcheetah")]
        candidates.extend(
            (name, f"{FOLDERS[name]}_50k") for name in ("point", "car", "halfcheetah")
        )
        for name, report_name in candidates:
            folder = root / "reports" / report_name
            if not (folder / "run_manifest.json").is_file():
                continue
            for native in [False] if name == "darkroom" else [False, True]:
                flag = "native" if native else "state"
                receipt = folder / f"{flag}_video_attempt.json"
                manifest = folder / (
                    "native_video_manifest.json" if native else "video_manifest.json"
                )
                if manifest.exists() or receipt.exists():
                    continue
                command = [sys.executable, "-m", "saferl.analysis.ecs_simulator_video", str(folder)]
                if native:
                    command.append("--native")
                with (folder / f"{flag}_video.log").open("w") as stream:
                    try:
                        result = subprocess.run(
                            command,
                            check=False,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            timeout=300,
                            env=os.environ | {"MUJOCO_GL": "egl"},
                        )
                        status = "completed" if result.returncode == 0 else "failed"
                    except subprocess.TimeoutExpired:
                        status = "timeout"
                write_json(receipt, {"status": status})
            if (folder / "video_manifest.json").exists() and not (
                folder / "phase3_wandb_artifact.json"
            ).exists():
                from saferl.analysis.ecs_checkpoint_wandb import export

                export(folder, "offline")
        update(root)
        if process is not None and process.poll() is not None:
            break
        if worker_pid is not None:
            try:
                os.kill(worker_pid, 0)
            except ProcessLookupError:
                break
        sleep(delay)
    status_file = root / "physics_progress.json"
    progress = json.loads(status_file.read_text()) if status_file.exists() else {}
    write_json(root / "watch_receipt.json", {"worker": worker_pid, "last_physics_status": progress})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--worker-pid", type=int)
    args = parser.parse_args()
    watch(args.root, args.worker_pid)
