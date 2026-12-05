"""Launch a baseline by catalogue id (dry run by default). Upstream baselines print the argv they would run in their
shared `bcsi` env; in-repo baselines (B3, B6-B14) print the module that trains them.

    python scripts/run_baseline.py --method B4_SCARED --env SafetyPointGoal --seed 0 --out runs/x [--execute]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True); ap.add_argument("--env", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="runs/baseline")
    ap.add_argument("--evidence-config", default=None)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    from bcsi.baselines import METHODS
    from bcsi.baselines.primary import upstream_launch as U
    meta = METHODS[a.method]
    name = f"{a.method}_{a.env}_s{a.seed}"
    if a.method in ("B4_SCARED", "B5_QBarrier"):
        cmd = U.build_upstream(a.method.split("_")[1], a.env, name, a.seed, a.out)
    elif a.method.endswith("EvidenceMatched"):
        cmd = U.build_evidence_matched(a.method.split("_")[1], a.env, a.evidence_config, name, a.seed, a.out)
    elif a.method in ("B1_MAML_penalty", "B2_SafeMeta"):
        algo = "MAML_constraint" if a.method.startswith("B1") else "SafeMeta"
        cmd = {"cwd": str(ROOT), "argv": [sys.executable, "scripts/upstream/run_safe_meta.py", "--algo", algo, "--env", a.env,
                                          "--split", "train", "--", "--seed", str(a.seed)], "env": {}}
    elif a.method == "B6_FCSRL-PO":
        cmd = {"cwd": str(ROOT), "argv": [sys.executable, "scripts/upstream/run_fcsrl_po.py", "--env", a.env.replace("BCSI-", ""),
                                          "--seed", str(a.seed)] + (["--evidence"] if a.env.startswith("BCSI-") else []), "env": {}}
    elif a.method == "B3_SafeAD":
        cmd = {"cwd": str(ROOT), "argv": [sys.executable, "-c",
               "from bcsi.baselines.primary.safe_ad.train import run; print('call run(make_env, train, test, SafeADConfig(...), n_inner, out)')"],
               "env": {}, "note": "Safe AD is driven from Python (bcsi.baselines.primary.safe_ad.train.run)"}
    else:
        cmd = {"note": f"{a.method} is a risk estimator/statistical baseline evaluated inside the experiment runners", "where": meta["where"]}
    print(json.dumps({"method": a.method, "status": meta["status"], "source": meta["source"], **cmd}, indent=2, default=str))
    if a.execute and "argv" in cmd:
        import os
        subprocess.run(cmd["argv"], cwd=cmd["cwd"], env={**os.environ, **cmd.get("env", {})}, check=True)


if __name__ == "__main__":
    main()
