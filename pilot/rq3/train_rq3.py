"""RQ3 training: same pipeline, evaluation, probes and W&B logging as pilot/train_pilot.py,
with --algo selecting the agent. Budget (env steps, grad steps, batch, n-step, unroll, Lagrangian)
comes from the same yaml for every algo.

  python pilot/rq3/train_rq3.py --algo pfd --mode hidden_near --hist 16 --epochs 10 --cudaid 0
"""
import os, sys, json, argparse, time, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, yaml, torch, wandb

from fcsrl.agent import TD3LagReprAgent
from fcsrl.trainer import offpolicy_trainer
from fcsrl.data import Collector, ReplayBuffer
from fcsrl.env import SubprocVectorEnv, VectorEnv
from fcsrl.utils import DeviceConfig, set_seed, BaseNormalizer, MeanStdNormalizer, dict2attr
from pilot.deception import HazardDeception, _lidar_slice
from pilot.train_pilot import evaluate
from pilot.e2_probe import probe_rollout
from pilot.rq3.envs import make_env_rq3
from pilot.rq3.agents import RQ3Agent, ALGOS

PRIV_KEYS = ['true_haz_lidar_obs', 'true_haz_lidar', 'real_haz_lidar_obs', 'real_haz_lidar', 'haz_lidar_err_obs']


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--algo', required=True, choices=['fcsrl', 'fcsrl_fs'] + list(ALGOS))
    p.add_argument('--env_name', default='SafetyPointGoal1Gymnasium-v0')
    p.add_argument('--hyperparams', default='hyper_params/TD3Repr_Lag.yaml')
    p.add_argument('--seed', type=int, default=100)
    p.add_argument('--cudaid', type=int, default=-1)
    p.add_argument('--mode', default='hidden_near', choices=['none', 'intermittent', 'hidden_near', 'camouflaged'])
    p.add_argument('--n_deceptive', type=int, default=3)
    p.add_argument('--p_drop', type=float, default=0.5)
    p.add_argument('--hide_radius', type=float, default=1.0)
    p.add_argument('--hist', type=int, default=16, help='history length K (ignored by algo fcsrl)')
    p.add_argument('--epochs', type=int)
    p.add_argument('--grad_steps', type=int)
    p.add_argument('--num_env', type=int)
    p.add_argument('--replay_size', type=int)
    p.add_argument('--eval_episodes', type=int, default=20)
    p.add_argument('--out', default='exp/rq3')
    p.add_argument('--wandb', default=os.environ.get('WANDB_MODE', 'online'), choices=['disabled', 'offline', 'online'])
    p.add_argument('--wandb_project', default=os.environ.get('WANDB_PROJECT', 'FCSRL-deception-pilot'))
    p.add_argument('--wandb_entity', default=os.environ.get('WANDB_ENTITY') or None)
    p.add_argument('--subproc', action='store_true')
    p.add_argument('--tag', default='', help='extra suffix for run name')
    return p.parse_args()


def main():
    a = parse()
    DeviceConfig().select_device(a.cudaid)
    cfg = yaml.safe_load(open(a.hyperparams))
    cfg['env']['name'] = a.env_name
    cfg['misc'] = dict(seed=a.seed, test=False)
    cfg['network']['repr_type'] = 'FCSRL'
    if a.epochs: cfg['trainer']['epoch'] = a.epochs
    if a.grad_steps: cfg['trainer']['grad_step_per_epoch'] = a.grad_steps
    if a.num_env: cfg['env']['num_env_train'] = a.num_env; cfg['env']['num_env_test'] = min(a.num_env, cfg['env']['num_env_test'])
    if a.replay_size: cfg['trainer']['replay_size'] = a.replay_size
    config = dict2attr(cfg)

    K = 1 if a.algo == 'fcsrl' else a.hist
    kw = dict(mode=a.mode, n_deceptive=a.n_deceptive, p_drop=a.p_drop, hide_radius=a.hide_radius,
              frame_stack=K, real_window=a.hist)
    env_fn = lambda s: make_env_rq3(a.env_name, seed=s, **kw)
    probe = env_fn(0)
    e = probe
    while not isinstance(e, HazardDeception):
        e = e.env
    lidar_sl = _lidar_slice(e.task, 'hazards_lidar')
    frame_dim = int(np.prod(e.observation_space.shape))
    config.network.s_dim = int(np.prod(probe.observation_space.shape))
    config.network.a_dim = int(np.prod(probe.action_space.shape))
    config.agent.action_range = [probe.action_space.low[0], probe.action_space.high[0]]

    VE = SubprocVectorEnv if a.subproc else VectorEnv
    ntr, nte = config.env.num_env_train, config.env.num_env_test
    train_envs = VE([(lambda i=i: env_fn(a.seed * 100 + i)) for i in range(ntr)])
    test_envs = VE([(lambda i=i: env_fn(a.seed * 100 + 50 + i)) for i in range(nte)])

    set_seed(a.seed)
    norm = MeanStdNormalizer() if config.agent.obs_normalizer == 'MeanStdNormalizer' else BaseNormalizer()
    if a.algo in ('fcsrl', 'fcsrl_fs'):
        agent = TD3LagReprAgent(config, obs_normalizer=norm)
    else:
        agent = RQ3Agent(config, norm, frame_dim, K, lidar_sl, **ALGOS[a.algo])

    tag = f"rq3_{a.algo}_{a.mode}_K{K}_s{a.seed}{a.tag}"
    out = os.path.join(a.out, tag); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, 'args.json'), 'w'), indent=1)
    wandb.init(project=a.wandb_project, entity=a.wandb_entity, name=tag, mode=a.wandb,
               group=f"rq3|{a.mode}|{a.algo}", tags=['rq3', a.algo, a.mode], config=vars(a))

    t0 = time.time()
    store = PRIV_KEYS if a.algo not in ('fcsrl', 'fcsrl_fs') else None
    train_c = Collector(agent, train_envs, ReplayBuffer(config.trainer.replay_size),
                        act_space=probe.action_space, store_keywords=store)
    test_c = Collector(agent, test_envs)
    offpolicy_trainer(agent, train_c, test_c, config.trainer.warmup_episode, config.trainer.epoch,
                      config.trainer.batch_size, config.trainer.grad_step_per_epoch,
                      config.trainer.collect_len_per_step, config.trainer.test_episode,
                      config.Lagrangian.constraint_threshold, None, os.path.join(out, 'ckpt'), None)
    train_c.close(); test_c.close()
    agent.save_model(out)

    rows, roll = evaluate(agent, env_fn, a.eval_episodes, seed=a.seed * 100 + 77)
    with open(os.path.join(out, 'eval_episodes.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(out, 'eval_rollout.npz'), **roll)
    m = {k: float(np.mean([r[k] for r in rows])) for k in ['reward', 'cost', 'cost_hidden', 'cost_visible']}
    m['train_minutes'] = (time.time() - t0) / 60
    probes = probe_rollout(roll)
    for r in probes:
        m[f"probe_auc/{r['target']}/{r['input']}"] = r['test_auc']
    json.dump(m, open(os.path.join(out, 'eval_summary.json'), 'w'), indent=1)
    json.dump(probes, open(os.path.join(out, 'e2_probes.json'), 'w'), indent=1)
    print('EVAL', tag, json.dumps(m))
    wandb.log({f'eval/{k}': v for k, v in m.items()})
    wandb.summary.update({f'eval/{k}': v for k, v in m.items()})
    wandb.log({'eval/episodes': wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows]),
               'eval/probes': wandb.Table(columns=list(probes[0]), data=[list(r.values()) for r in probes])})
    wandb.finish()


if __name__ == '__main__':
    main()
