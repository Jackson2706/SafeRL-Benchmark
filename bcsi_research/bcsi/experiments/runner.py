"""Single entry point for every experiment config.

    python -m bcsi.experiments.runner --config configs/experiments/I_weak_alignment.yaml --dry-run
    python -m bcsi.experiments.runner --config ... --print-config seeds.root=3
    python -m bcsi.experiments.runner --config ... --execute [--allow-wandb]

`--allow-wandb` only stops the runner from forcing WANDB_MODE=disabled on child processes of Experiment L; the
in-process runners (H-K) never log to W&B.

Default is DRY RUN: the config is resolved and statically validated and the execution plan is printed; nothing is
constructed, simulated or logged. `--execute` is required to run anything (not used in the implementation phase).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from bcsi.utils.config import ROOT, dump, get_dotted, load_config, validate

KINDS = ("synthetic_H", "synthetic_I", "synthetic_J", "synthetic_J_missing", "trackB_H", "trackB_H_factorial",
         "trackB_K", "benchmark_L")


def plan(cfg: dict) -> dict:
    """Static execution plan: what would run, with which seeds and where outputs go. No side effects."""
    kind = get_dotted(cfg, "experiment.kind")
    if kind not in KINDS:
        raise ValueError(f"experiment.kind must be one of {KINDS}, got {kind}")
    seeds = cfg["seeds"]
    p = {"experiment_id": cfg["experiment_id"], "kind": kind, "track": cfg["track"], "environment": cfg["environment"].get("name"),
         "method": cfg["method"].get("name"), "seeds": seeds, "output_dir": cfg["output_dir"], "status": cfg["status"]}
    if kind == "benchmark_L":
        p["commands"] = benchmark_commands(cfg, dry=True)
    return p


def benchmark_commands(cfg: dict, dry: bool = True) -> list:
    """Experiment L: one command per (method, environment, seed) cell of the matrix whose status is not `blocked`."""
    from bcsi.baselines.primary.upstream_launch import build_upstream
    cmds = []
    for cell in cfg["experiment"]["matrix"]:
        if cell["status"] in ("blocked", "conditional"):         # conditional cells need a manual decision (C4)
            cmds.append({"cell": cell, "skipped": cell["status"], "reason": cell.get("reason")}); continue
        for s in cfg["seeds"]["runs"]:
            name = f"L_{cell['method']}_{cell['env']}_s{s}"
            out = str(Path(cfg["output_dir"]) / name)
            if cell["method"] in ("SCARED", "QBarrier"):
                cmds.append({"cell": cell, "seed": s, **build_upstream(cell["method"], cell["env"], name, s, out)})
            elif cell["method"] in ("SafeMeta", "MAML_constraint"):
                mcfg = "b2_safemeta" if cell["method"] == "SafeMeta" else "b1_maml_penalty"
                margs = _method_args(mcfg)
                for split in ("train", "test"):          # one split per process (global upstream patches)
                    cmds.append({"cell": cell, "split": split,
                                 "argv": [sys.executable, "scripts/upstream/run_safe_meta.py", "--algo", cell["method"],
                                          "--env", cell["env"], "--split", split, "--", "--seed", str(s)] + margs})
            elif cell["method"] == "SafeAD":
                cmds.append({"cell": cell, "skipped": "no CLI", "reason": "Safe AD is driven from Python "
                             "(bcsi.baselines.primary.safe_ad.train.run); no command-line entry point yet"})
            elif cell["method"] == "BCSI-Std":
                cmds.append({"cell": cell, "argv": [sys.executable, "-m", "bcsi.experiments.runner", "--config",
                                                    cell["config"], "--execute", f"seeds.root={s}"]})
            else:
                raise KeyError(cell["method"])
    return cmds


def _method_args(name: str) -> list:
    p = ROOT / "configs/methods" / f"{name}.yaml"
    if not p.exists():
        return []
    return [str(x) for x in (yaml.safe_load(open(p)).get("method", {}).get("meta_args") or [])]


# experiment kind -> the dataclass its `params` must construct (static schema check, C4 blocker 6)
def _param_schema(kind):
    if kind in ("trackB_H", "trackB_H_factorial", "trackB_K"):
        import dataclasses
        from bcsi.experiments import learned as Lr
        return {f.name for f in dataclasses.fields(Lr.KConfig if kind == "trackB_K" else Lr.HConfig)}
    return None


def check_dispatch(cfg: dict) -> list:
    """Problems that would make an execution run something other than what the config claims."""
    problems = []
    st = cfg.get("status", {}).get("implementation")
    if st == "conditional":
        problems.append("status.implementation=conditional: this config has no dedicated dispatch (it would run its "
                        "parent experiment); wire it before executing")
    kind = get_dotted(cfg, "experiment.kind")
    schema = _param_schema(kind)
    if schema is not None:
        params = cfg["experiment"].get("params")
        if params is not None and not isinstance(params, dict):
            problems.append("experiment.params must be a mapping")
            params = {}
        extra = set(params or {}) - schema
        if extra:
            problems.append(f"experiment.params keys not accepted by {kind}: {sorted(extra)}")
    return problems


def execute(cfg: dict, allow_wandb: bool):
    dp = check_dispatch(cfg)
    if dp or cfg["status"].get("implementation") == "blocked":
        raise RuntimeError("refusing to execute: " + "; ".join(dp or ["blocked configuration"]))
    import numpy as np
    from bcsi.utils.manifest import write_manifest
    from bcsi.utils.seeding import streams
    out = Path(cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    dump(cfg, str(out / "config.yaml")); write_manifest(cfg, out)
    st = streams(int(cfg["seeds"]["root"]))
    rng_data, rng_base = np.random.default_rng(st["data"]), np.random.default_rng(st["baseline"])
    kind = cfg["experiment"]["kind"]; e = cfg["experiment"]
    from bcsi.experiments import synthetic as S
    if kind == "synthetic_I":
        return S.run_I(e["params"], rng_data, rng_base, out / "rows.jsonl")
    if kind == "synthetic_J":
        return S.run_J(e["params"], rng_data, rng_base, out / "rows.jsonl")
    if kind == "synthetic_J_missing":
        return S.run_J_missingness(e["params"], rng_data, out / "rows.jsonl")
    if kind == "synthetic_H":
        return S.run_H_synthetic(e["params"], rng_data, rng_base, out / "rows.jsonl")
    from bcsi.envs.registry import make_env
    from bcsi.experiments import learned as Lr
    tasks = _tasks(cfg)
    tr = [t for t in tasks if t.split == "train"]; te = [t for t in tasks if t.split == "test"]
    if kind in ("trackB_H", "trackB_H_factorial"):
        hc = Lr.HConfig(**(e.get("params") or {}))
        tr, te = tr[: hc.n_phase1_tasks], te[: hc.n_test_tasks]
        if kind == "trackB_H":
            return Lr.run_H_darkroom(hc, make_env(cfg["environment"]), tr, te, out, rng_data)
        return Lr.run_H_factorial(hc, lambda: make_env(cfg["environment"]), tr, te, out, int(cfg["seeds"]["root"]))
    if kind == "trackB_K":
        kc = Lr.KConfig(**(e.get("params") or {}))
        return Lr.run_K_navigation(kc, make_env(cfg["environment"]), tr[: kc.n_phase1_tasks], te[: kc.n_test_tasks], out, rng_data)
    if kind == "benchmark_L":
        import os
        import subprocess
        status = []                                              # one failing cell does not stop the matrix (C4)
        for c in benchmark_commands(cfg, dry=False):
            if "argv" not in c:
                status.append({"cell": c["cell"], "result": c.get("skipped")}); continue
            env = {**os.environ, **c.get("env", {})}
            if not allow_wandb:
                env["WANDB_MODE"] = "disabled"
            try:
                rc = subprocess.run(c["argv"], cwd=c.get("cwd", str(ROOT)), env=env).returncode
            except OSError as err:                                   # missing executable / cwd: record, continue
                rc = f"OSError: {err}"
            status.append({"cell": c["cell"], "seed": c.get("seed"), "split": c.get("split"), "returncode": rc})
            (out / "matrix_status.json").write_text(json.dumps(status, indent=2, default=str))   # after every cell
        (out / "matrix_status.json").write_text(json.dumps(status, indent=2, default=str))
        if any(s_.get("returncode") not in (None, 0) for s_ in status):
            raise RuntimeError(f"Experiment L: some cells failed; see {out / 'matrix_status.json'}")
        return status


def _tasks(cfg):
    name = cfg["environment"]["name"].replace("BCSI-", "")
    if name == "SafeDarkRoom":
        from bcsi.envs.standard.darkroom import UPSTREAM_DEFAULTS, task_split
        return task_split(cfg["environment"].get("base") or UPSTREAM_DEFAULTS, cfg["environment"].get("repo", "qbarrier"))
    from bcsi.envs.standard.safety_gym import GOAL_DEFAULTS, VEL_DEFAULTS, task_split
    tt = "goal" if "Goal" in name else "velocity"
    return task_split(tt, GOAL_DEFAULTS if tt == "goal" else VEL_DEFAULTS[cfg["environment"].get("repo", "qbarrier")])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="(default) resolve, validate and print the plan")
    ap.add_argument("--print-config", action="store_true")
    ap.add_argument("--execute", action="store_true", help="actually run (never used in the implementation phase)")
    ap.add_argument("--allow-wandb", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    problems = validate(cfg)
    if a.print_config:
        print(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=False))
    if problems:
        print("CONFIG PROBLEMS:\n  " + "\n  ".join(problems)); return 2
    if a.dry_run and a.execute:
        print("--dry-run and --execute are mutually exclusive"); return 2
    if not a.execute:
        print(json.dumps(plan(cfg) | {"dispatch_problems": check_dispatch(cfg)}, indent=2, default=str)); return 0
    if cfg["status"].get("implementation") == "blocked":
        print("refusing to execute a blocked configuration"); return 3
    dp = check_dispatch(cfg)
    if dp:
        print("refusing to execute:\n  " + "\n  ".join(dp)); return 4
    execute(cfg, a.allow_wandb); return 0


if __name__ == "__main__":
    sys.exit(main())
