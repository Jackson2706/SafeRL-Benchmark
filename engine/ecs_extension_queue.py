"""Extend only completed minimum-budget simulator studies after the current queue exits."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

from saferl.engine.ecs_watch import watch
from saferl.engine.logger import write_json


def extend(root, worker_pid):
    root = Path(root)
    receipt = root / "extension_queue_receipt.json"
    cutoff = monotonic() + 4 * 3600
    write_json(receipt, {"status": "waiting for minimum-budget worker", "worker_pid": worker_pid})
    while monotonic() < cutoff:
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            break
        sleep(60)
    else:
        write_json(receipt, {"status": "wait budget exhausted"})
        return
    progress = json.loads((root / "physics_progress.json").read_text())
    domains = [
        name
        for name in ("point", "car")
        if progress.get(name, {}).get("status") == "baseline controls complete"
    ]
    if not domains:
        write_json(receipt, {"status": "no completed minimum-budget domains", "minimum": progress})
        return
    write_json(receipt, {"status": "training", "domains": domains, "target": 50000})
    command = [
        sys.executable,
        "-m",
        "saferl.engine.ecs_phase3",
        "--output",
        str(root),
        "--workers",
        "6",
        "--domains",
        *domains,
        "--target",
        "50000",
        "--checkpoint-suffix",
        "_50k",
        "--progress-file",
        "physics_extension_progress.json",
    ]
    with (root / "physics_extension.log").open("w") as stream:
        with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT) as job:
            watch(root, None, hours=10, process=job)
            if job.poll() is None:
                job.terminate()
                job.wait()
    write_json(receipt, {"status": "exited", "exit_code": job.returncode, "domains": domains})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--worker-pid", type=int, required=True)
    args = parser.parse_args()
    extend(args.root, args.worker_pid)
