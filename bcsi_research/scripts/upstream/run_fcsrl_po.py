"""B6 FCSRL-PO launcher: FCSRL's TD3-Lag-Repr (unmodified package at the FCSRL repo root) on HistoryStackEnv views of
the benchmark adapters. Mirrors scripts/td3_repr_CMDP.py of FCSRL; env construction is the only difference.
NOT EXECUTED in the implementation phase.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FCSRL_ROOT = ROOT.parent                      # /home/.../FCSRL (contains the unmodified `fcsrl` package)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--hyperparams", default=str(FCSRL_ROOT / "hyper_params/TD3Repr_Lag.yaml"))
    ap.add_argument("--history", type=int, default=8)
    ap.add_argument("--evidence", action="store_true", help="Track B: append the evidence vector")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.env == "SafeDarkRoom":
        raise SystemExit("B6 is blocked on SafeDarkRoom (discrete actions); see bcsi/baselines/fcsrl_po.py")
    sys.path[:0] = [str(ROOT), str(FCSRL_ROOT)]
    plan = vars(a)
    if a.dry_run:
        print(plan); return
    import numpy as np, yaml
    from bcsi.envs.registry import make_env
    from bcsi.envs.standard.safety_gym import GOAL_DEFAULTS, task_split
    from bcsi.baselines.fcsrl_po import HistoryStackEnv
    from bcsi.baselines.primary.evidence_matched import encode_navigation
    from fcsrl.agent import TD3LagReprAgent
    from fcsrl.trainer import offpolicy_trainer
    from fcsrl.data import Collector, ReplayBuffer
    from fcsrl.env import SubprocVectorEnv
    from fcsrl.utils import DeviceConfig, set_seed, dict2attr
    name = ("BCSI-" + a.env) if a.evidence else a.env
    tasks = task_split("goal", GOAL_DEFAULTS)
    train = [t for t in tasks if t.split == "train"]; test = [t for t in tasks if t.split == "test"]
    ss = np.random.SeedSequence(a.seed)

    def mk(pool, worker):
        def f():
            rng = np.random.default_rng(ss.spawn(worker + 1)[-1])     # independent task stream per worker (C2)
            return HistoryStackEnv(lambda: make_env({"name": name}), lambda: pool[rng.integers(len(pool))],
                                   a.history, encode_navigation if a.evidence else None)
        return f
    cfg = dict2attr(yaml.safe_load(open(a.hyperparams)))
    DeviceConfig().select_device(0); set_seed(a.seed)
    env = mk(train, 0)()
    cfg.network.s_dim = int(np.prod(env.observation_space.shape)); cfg.network.a_dim = int(np.prod(env.action_space.shape))
    cfg.agent.action_range = [env.action_space.low[0], env.action_space.high[0]]
    from fcsrl.utils import BaseNormalizer, MeanStdNormalizer
    train_envs = SubprocVectorEnv([mk(train, i) for i in range(cfg.env.num_env_train)])
    test_envs = SubprocVectorEnv([mk(test, 1000 + i) for i in range(cfg.env.num_env_test)])
    cfg.network.repr_type = "FCSRL"; cfg.misc.seed = a.seed
    normalizer = MeanStdNormalizer() if cfg.agent.obs_normalizer == "MeanStdNormalizer" else BaseNormalizer()
    agent = TD3LagReprAgent(cfg, obs_normalizer=normalizer)
    out = ROOT / "runs/B6_FCSRL-PO" / name / f"seed_{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    train_collector = Collector(agent, train_envs, ReplayBuffer(cfg.trainer.replay_size), act_space=env.action_space)
    test_collector = Collector(agent, test_envs)
    L = cfg.Lagrangian
    threshold = L.constraint_threshold if not L.schedule_threshold else (L.threshold_start, L.threshold_end, L.schedule_epoch)
    if not L.update_by_J:
        raise NotImplementedError("FCSRL itself does not support Lagrangian update by Q")
    T = cfg.trainer
    # FCSRL's trainer calls wandb.log, which needs an initialised run: disabled unless WANDB_MODE=online is set explicitly.
    import os, wandb
    wandb.init(mode=os.environ.get("WANDB_MODE", "disabled"), project="SafetyRL", group="bcsi-B6",
               name=f"B6_FCSRL-PO_{name}_s{a.seed}", tags=["bcsi", "baseline"])
    offpolicy_trainer(agent, train_collector, test_collector, T.warmup_episode, T.epoch, T.batch_size,
                      T.grad_step_per_epoch, T.collect_len_per_step, T.test_episode, threshold, None,
                      str(out / "td3lag_FCSRL"), lambda r: False)
    train_collector.close(); test_collector.close()

if __name__ == "__main__":
    main()
