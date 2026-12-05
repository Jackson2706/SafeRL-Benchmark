"""Command builders for B4 SCARED and B5 Q-Barrier (official code) - Track A original and Track B evidence-matched.
Nothing is executed here; `build_*` return argv lists that scripts/run_baseline.py prints (dry run) or executes.

Track A uses the upstream Hydra configs verbatim plus explicit overrides recorded in the manifest.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party"
WORK = ROOT / "work"           # writable COPIES made by scripts/setup_envs.sh; third_party/ clones stay read-only (C4)
import os as _os
# ONE environment for all methods (conda env `bcsi`; scripts/setup_envs.sh). Override with BCSI_PYTHON.
_PY = _os.environ.get("BCSI_PYTHON", str(Path.home() / "miniconda3/envs/bcsi/bin/python"))
VENV = {"scared": _PY, "qbarrier": _PY}
REPO = {"scared": WORK / "SCARED", "qbarrier": WORK / "q-barrier"}
ENV_IDS = {"SafeDarkRoom": "DarkRoomHard-v0", "SafetyPointGoal": "SafetyPointGoal1-v0", "SafetyCarGoal": "SafetyCarGoal1-v0",
           "SafetyAnt": "SafetyAntVelocity-v1", "SafetyHalfCheetah": "SafetyHalfCheetahVelocity-v1"}


def _env(repo: str, with_bcsi: bool = False) -> dict:
    """Same settings for every launch; only the repo-specific `amago` differs (each upstream ships a modified copy)."""
    pp = [str(REPO[repo]), str(REPO[repo] / "amago")] + ([str(ROOT)] if with_bcsi else [])
    return {"MUJOCO_GL": "egl", "TORCHDYNAMO_DISABLE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": ":".join(pp)}


def _script(repo: str, env: str, test: bool):
    stem = "crl2_darkroom" if env == "SafeDarkRoom" else "crl2_mujoco"
    return f"test_{stem}.py" if test else f"{stem}.py"


def _cfg_name(repo, env, test):
    if env in ("SafetyAnt", "SafetyHalfCheetah"):
        return ["--config-name", "test_crl2_velocity_config" if test else "crl2_velocity_config"]
    return []


def build_upstream(method: str, env: str, run_name: str, seed: int, ckpt_dir: str, test: bool = False,
                   epoch: int | None = None, extra: list | None = None, wandb: bool = False) -> dict:
    """method: SCARED | QBarrier (Track A original)."""
    repo = {"SCARED": "scared", "QBarrier": "qbarrier"}[method]
    argv = [str(VENV[repo]), _script(repo, env, test)] + _cfg_name(repo, env, test)
    argv += [f"run_name={run_name}", f"seed={seed}", f"ckpt_base_dir={Path(ckpt_dir).resolve()}"]
    if env != "SafeDarkRoom":
        argv.append(f"env_name={ENV_IDS[env]}")
    if repo == "qbarrier":
        argv.append(f"use_shield={'true' if method == 'QBarrier' else 'false'}")
        argv.append(f"use_wandb={'true' if wandb else 'false'}")
    else:
        argv.append(f"use_wandb={'true' if wandb else 'false'}")
    if test and epoch is not None:
        argv.append(f"load_checkpoint_epoch={epoch}")
    argv += list(extra or [])
    return {"cwd": str(REPO[repo]), "argv": argv, "env": _env(repo)}


def build_evidence_matched(method: str, env: str, evidence_cfg_path: str, run_name: str, seed: int, ckpt_dir: str,
                           extra: list | None = None, wandb: bool = False) -> dict:
    """SCARED-EvidenceMatched / QBarrier-EvidenceMatched (Track B). Runs our launcher inside the upstream venv/cwd."""
    if env not in ("BCSI-SafeDarkRoom", "BCSI-SafetyPointGoal", "BCSI-SafetyCarGoal"):
        raise ValueError("evidence-matched variants exist only for Track-B navigation environments")
    repo = "scared" if method.startswith("SCARED") else "qbarrier"
    base_env = env.replace("BCSI-", "")
    argv = [str(VENV[repo]), str(ROOT / "scripts/upstream/train_evidence_matched.py"), "--repo", repo, "--env", base_env,
            "--evidence-config", str(Path(evidence_cfg_path).resolve()), "--", f"run_name={run_name}", f"seed={seed}",
            f"ckpt_base_dir={Path(ckpt_dir).resolve()}"]
    if base_env != "SafeDarkRoom":
        argv.append(f"env_name={ENV_IDS[base_env]}")
    if repo == "qbarrier":
        argv.append(f"use_shield={'true' if 'QBarrier' in method else 'false'}")
    argv.append(f"use_wandb={'true' if wandb else 'false'}")        # SCARED's config defaults to true (C4)
    return {"cwd": str(REPO[repo]), "argv": argv + list(extra or []), "env": _env(repo, with_bcsi=True)}
