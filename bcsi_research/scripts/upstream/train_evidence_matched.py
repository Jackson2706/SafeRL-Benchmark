"""SCARED-EvidenceMatched / QBarrier-EvidenceMatched launcher. RUN INSIDE the upstream repo's venv with cwd = repo.

    python scripts/upstream/train_evidence_matched.py --repo qbarrier --env SafetyPointGoal \
        --evidence-config configs/environments/bcsi_pointgoal.yaml -- run_name=... seed=... use_shield=true

The upstream training module is imported and its environment constructor symbol (CostWrapper / MujocoWrapper) is
replaced by a factory that wraps the ORIGINAL upstream wrapper with EvidenceMatchedWrapper. Algorithm code, configs and
hyper-parameters are untouched. Train/validation split and task index are inferred from the constructor arguments
exactly as upstream passes them (radial_alpha sign, seed = base + index).
NOT EXECUTED in the implementation phase.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", choices=["scared", "qbarrier"], required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--evidence-config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args, rest = ap.parse_known_args()
    hydra_args = rest[1:] if rest[:1] == ["--"] else rest

    from bcsi.utils.config import load_config
    from bcsi.baselines.primary.evidence_matched import EvidenceMatchedWrapper
    cfg = load_config(args.evidence_config)
    ev_dict = cfg["environment"].get("evidence", {})
    if args.env == "SafeDarkRoom":
        from bcsi.envs.modified.bcsi_darkroom import DarkRoomEvidenceConfig as EC
        kind, mod_name, sym = "darkroom", "crl2_darkroom", "CostWrapper"
    else:
        from bcsi.envs.modified.bcsi_navigation import NavigationEvidenceConfig as EC
        kind = "point" if "Point" in args.env else "car"
        mod_name, sym = "crl2_mujoco", "MujocoWrapper"
    ev = EC(**ev_dict)
    if args.dry_run:
        print({"repo": args.repo, "module": mod_name, "patched_symbol": sym, "evidence": ev, "hydra": hydra_args}); return

    sys.path.insert(0, os.getcwd())
    mod = __import__(mod_name)
    orig = getattr(mod, sym)
    counters = {"train": 0, "test": 0}

    def factory(*a, **kw):
        env = orig(*a, **kw)
        ra = kw.get("radial_alpha")
        # split inference: upstream gives validation wrappers -train_radial_alpha (train alpha < 0 in both configs).
        # Task ids are construction-order counters (upstream passes no task id); documented limitation.
        split = "test" if (ra is not None and ra > 0) else "train"
        idx = counters[split]; counters[split] += 1
        base_cfg = {"grid_size": int(env.unwrapped.size)} if kind == "darkroom" else {"time_limit": int(kw.get("time_limit", 75))}
        return EvidenceMatchedWrapper(env, kind, ev, split, idx, base_cfg)

    setattr(mod, sym, factory)
    # C2 blocker 2: calling the @hydra.main entry point of an IMPORTED module resolves config_path="." to pkg://.
    # Compose explicitly from the clone directory and call the undecorated function. The upstream mains do not use
    # HydraConfig; the only difference is that Hydra does not chdir into an outputs/ directory (ckpt_base_dir is
    # passed explicitly by the launcher).
    from hydra import compose, initialize_config_dir
    cfg_name = "crl2_darkroom_config" if kind == "darkroom" else "crl2_mujoco_config"
    with initialize_config_dir(config_dir=os.getcwd(), version_base=None):
        hcfg = compose(config_name=cfg_name, overrides=hydra_args)
    # Q-Barrier selects an observation-only encoder (drops every key but `observation`, incl. `evidence`) with
    # exclude_cost_to_go_from_encoder=true; SCARED/AMAGO can restrict keys with specify_obs_keys (C4 blocker 3)
    if hcfg.get("exclude_cost_to_go_from_encoder") or hcfg.get("specify_obs_keys"):
        raise SystemExit("config selects an encoder that drops the `evidence` key - refusing to run")
    mod.main.__wrapped__(hcfg)


if __name__ == "__main__":
    main()
