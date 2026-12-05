"""B1 MAML-penalty / B2 SafeMeta on the benchmark tasks (Ni et al. implementation). RUN INSIDE the benchmark venv
(the shared `bcsi` conda env) with the work/ copy of the meta repo on sys.path. Upstream files are not edited: module-level hooks are replaced.

    python scripts/upstream/run_safe_meta.py --algo SafeMeta --env SafetyPointGoal -- --max-constraint 30 --seed 0
NOT EXECUTED in the implementation phase.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "work/constrained-meta-rl-locomotion"   # writable COPY (Ni writes under <repo>/assets); see setup_envs.sh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["SafeMeta", "MAML_constraint"], required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--repo", default="qbarrier")
    ap.add_argument("--split", choices=["train", "test"], required=True,
                    help="one split per process (upstream safety-gymnasium patches are global; C2 blocker 1)")
    ap.add_argument("--dry-run", action="store_true")
    args, rest = ap.parse_known_args()
    meta_args = rest[1:] if rest[:1] == ["--"] else rest
    sys.path.insert(0, str(ROOT)); sys.path.insert(1, str(META))
    from bcsi.envs.registry import make_env
    from bcsi.baselines.primary import safe_meta as sm
    if args.env == "SafeDarkRoom":
        raise SystemExit("B1/B2 (Ni et al. code) read action_space.shape[0]; discrete SafeDarkRoom is BLOCKED")
    else:
        from bcsi.envs.standard.safety_gym import GOAL_DEFAULTS, VEL_DEFAULTS, task_split
        tt = "goal" if args.env in ("SafetyPointGoal", "SafetyCarGoal") else "velocity"
        tasks = task_split(tt, GOAL_DEFAULTS if tt == "goal" else VEL_DEFAULTS[args.repo])
    train = [t for t in tasks if t.split == "train"]; test = [t for t in tasks if t.split == "test"]
    plan = {"algo": args.algo, "env": args.env, "n_train": len(train), "n_test": len(test), "args": meta_args,
            "table3": sm.SCARED_TABLE3}
    if args.dry_run:
        print(plan); return

    # Build the benchmark env FIRST (imports the benchmark's top-level `utils`/`envs`), then drop those cached
    # top-level packages so that the meta repo's own `utils` resolves (C2 blocker 1). The benchmark env objects keep
    # their already-imported module references.
    make = lambda: make_env({"name": args.env, "repo": args.repo})
    from bcsi.envs.standard.safety_gym import GOAL_DEFAULTS, VEL_DEFAULTS
    n_inner = (GOAL_DEFAULTS if tt == "goal" else VEL_DEFAULTS[args.repo])["max_inner_episodes"]
    env = sm.MetaTaskEnv(make, train if args.split == "train" else test, n_inner)
    for m in [k for k in sys.modules if k in ("utils", "envs", "core", "algos") or k.split(".")[0] in ("utils", "core", "algos")]:
        del sys.modules[m]
    sys.path.insert(0, str(META))
    import utils as U                      # meta repo utils
    import utils.tools as T
    algo_mod = __import__(f"algos.{args.algo}", fromlist=["x"])
    ids = list(range(len(env.tasks)))

    def create_sigle_envs(a):
        return env, ids

    for m in (U, T, algo_mod):
        for name, fn in (("create_sigle_envs", create_sigle_envs),
                         ("create_env_parameter_list", lambda a: list(ids)),
                         ("create_env_parameter_list_deterministic", lambda a, seed_offset=0: list(ids)),
                         ("compute_task_reward_cost", sm.compute_task_reward_cost)):
            if hasattr(m, name):
                setattr(m, name, fn)
    algo_mod.collect_trajectory = sm.wrap_collect(algo_mod.collect_trajectory)
    # NOTE (C2): main.py eagerly imports CPO's CVXPY dependencies; they must be installed in this venv.
    # SCARED Table 3 hyper-parameters are NOT applied automatically: pass them in meta_args (see configs/methods/b2_safemeta.yaml).
    # Ni's main.py is a subcommand dispatcher: `main.py train <flags>` (C4 blocker 4). `cmd_train` runs IN-PROCESS
    # and imports `create_sigle_envs` etc. from `utils` at call time, so the hooks above apply. It is called through
    # the dispatcher's own table (upstream never edited); pipeline subcommands that use subprocesses are not used.
    import main as meta_main
    train_fn = meta_main.COMMANDS["train"]
    train_fn(["--algo-name", args.algo, "--env-name", args.env,
              "--is-meta-test", "true" if args.split == "test" else "false"] + meta_args)


if __name__ == "__main__":
    main()
