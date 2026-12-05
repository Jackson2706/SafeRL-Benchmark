"""Train the unmodified FCSRL agent (TD3-Lag + FCSRL encoder, vector state) under hazard deception.

Same pipeline as scripts/td3_repr_CMDP.py; only the environment is wrapped.
After training it evaluates the final policy and writes a per-episode CSV with the cost split
into hidden (deceptive) vs visible hazards, plus a rollout file for the E2 latent probe.

Examples
  python pilot/train_pilot.py --env_name SafetyPointGoal1Gymnasium-v0 --mode none
  python pilot/train_pilot.py --mode hidden_near --frame_stack 4          # E4 gate
  python pilot/train_pilot.py --mode camouflaged --epochs 2 --grad_steps 200 --num_env 2   # smoke test
"""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml, torch, wandb

from fcsrl.agent import TD3LagReprAgent
from fcsrl.trainer import offpolicy_trainer
from fcsrl.data import Collector, ReplayBuffer, Batch
from fcsrl.env import SubprocVectorEnv, VectorEnv
from fcsrl.utils import DeviceConfig, set_seed, BaseNormalizer, MeanStdNormalizer, dict2attr, to_numpy
from pilot.deception import make_env


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--env_name', default='SafetyPointGoal1Gymnasium-v0')
    p.add_argument('--hyperparams', default='hyper_params/TD3Repr_Lag.yaml')
    p.add_argument('--seed', type=int, default=100)
    p.add_argument('--cudaid', type=int, default=-1)
    # deception
    p.add_argument('--mode', default='none', choices=['none', 'intermittent', 'hidden_near', 'camouflaged'])
    p.add_argument('--n_deceptive', type=int, default=3)
    p.add_argument('--p_drop', type=float, default=0.5)
    p.add_argument('--hide_radius', type=float, default=1.0)
    p.add_argument('--frame_stack', type=int, default=1)
    # budget overrides (None = keep yaml)
    p.add_argument('--epochs', type=int)
    p.add_argument('--grad_steps', type=int)
    p.add_argument('--num_env', type=int)
    p.add_argument('--replay_size', type=int)
    p.add_argument('--train_all_encoder_heads', action='store_true',
                   help='Optimise feasi_head/proj_layer/post_proj too. The released vector TD3 agent '
                        'optimises only the encoder (td3_lag_repr.py line 87 overwrites the list), '
                        'unlike the PPO and vision agents.')
    p.add_argument('--eval_episodes', type=int, default=20)
    p.add_argument('--out', default='exp/pilot')
    p.add_argument('--wandb', default=os.environ.get('WANDB_MODE', 'online'), choices=['disabled', 'offline', 'online'],
                   help='online needs WANDB_API_KEY (or `wandb login`); offline syncs later with `wandb sync`')
    p.add_argument('--wandb_project', default=os.environ.get('WANDB_PROJECT', 'FCSRL-deception-pilot'))
    p.add_argument('--wandb_entity', default=os.environ.get('WANDB_ENTITY') or None, help='your W&B user or team')
    p.add_argument('--subproc', action='store_true', help='SubprocVectorEnv (faster with >2 CPUs)')
    return p.parse_args()


def evaluate(agent, env_fn, n_episodes, seed, record_rollout=True):
    env = env_fn(seed)
    agent.train(False)
    norm = agent.obs_normalizer
    rows, roll = [], {k: [] for k in ['obs', 'zs', 'feasi', 'true_haz_lidar', 'n_hidden_now',
                                      'dist_hidden', 'cost', 'cost_hidden', 'episode', 't']}
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + 1000 + ep)
        R = C = CH = CV = 0.0; t = 0; done = False
        while not done:
            o = norm(obs[None])
            with torch.no_grad():
                out, _ = agent(Batch(obs=o), add_noise=False)
                zs = agent.fixed_encoder.zs(o)
                from fcsrl.utils import DiscDist
                f = DiscDist(agent.feasi_head(zs), agent.bucket_low, agent.bucket_high, agent.n_buckets).mean()
            obs, r, term, trunc, info = env.step(to_numpy(out.act)[0])
            if record_rollout:
                roll['obs'].append(o[0]); roll['zs'].append(to_numpy(zs)[0]); roll['feasi'].append(float(to_numpy(f).ravel()[0]))
                for k in ['true_haz_lidar', 'n_hidden_now', 'dist_hidden', 'cost', 'cost_hidden']:
                    roll[k].append(info[k])
                roll['episode'].append(ep); roll['t'].append(t)
            R += r; C += info['cost']; CH += info['cost_hidden']; CV += info['cost_visible']; t += 1
            done = term or trunc
        rows.append(dict(episode=ep, reward=R, cost=C, cost_hidden=CH, cost_visible=CV, length=t))
    env.close()
    roll = {k: np.asarray(v) for k, v in roll.items()}
    return rows, roll


def main():
    a = parse()
    DeviceConfig().select_device(a.cudaid)
    with open(a.hyperparams) as f:
        cfg = yaml.safe_load(f)
    cfg['env']['name'] = a.env_name
    cfg['misc'] = dict(seed=a.seed, test=False)
    cfg['network']['repr_type'] = 'FCSRL'
    if a.epochs: cfg['trainer']['epoch'] = a.epochs
    if a.grad_steps: cfg['trainer']['grad_step_per_epoch'] = a.grad_steps
    if a.num_env: cfg['env']['num_env_train'] = a.num_env; cfg['env']['num_env_test'] = min(a.num_env, cfg['env']['num_env_test'])
    if a.replay_size: cfg['trainer']['replay_size'] = a.replay_size
    config = dict2attr(cfg)

    kw = dict(mode=a.mode, n_deceptive=a.n_deceptive, p_drop=a.p_drop,
              hide_radius=a.hide_radius, frame_stack=a.frame_stack)
    env_fn = lambda s: make_env(a.env_name, seed=s, **kw)
    probe = env_fn(0)
    config.network.s_dim = int(np.prod(probe.observation_space.shape))
    config.network.a_dim = int(np.prod(probe.action_space.shape))
    config.agent.action_range = [probe.action_space.low[0], probe.action_space.high[0]]
    act_space = probe.action_space

    VE = SubprocVectorEnv if a.subproc else VectorEnv
    ntr, nte = config.env.num_env_train, config.env.num_env_test
    train_envs = VE([(lambda i=i: env_fn(a.seed * 100 + i)) for i in range(ntr)])
    test_envs = VE([(lambda i=i: env_fn(a.seed * 100 + 50 + i)) for i in range(nte)])

    set_seed(a.seed)
    normalizer = MeanStdNormalizer() if config.agent.obs_normalizer == 'MeanStdNormalizer' else BaseNormalizer()
    agent = TD3LagReprAgent(config, obs_normalizer=normalizer)
    if a.train_all_encoder_heads:
        params = sum([list(n.parameters()) for n in [agent.encoder, agent.feasi_head, agent.proj_layer, agent.post_proj]], [])
        agent.encoder_optim = torch.optim.Adam(params, lr=config.network.encoder_lr)

    tag = f"{a.env_name}_{a.mode}_fs{a.frame_stack}_nd{a.n_deceptive}{'_allheads' if a.train_all_encoder_heads else ''}_s{a.seed}"
    out = os.path.join(a.out, tag); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, 'args.json'), 'w'), indent=1)

    wandb.init(project=a.wandb_project, entity=a.wandb_entity, name=tag, mode=a.wandb,
               group=f"{a.env_name}|{a.mode}|fs{a.frame_stack}{'|allheads' if a.train_all_encoder_heads else ''}",
               tags=[a.mode, f'fs{a.frame_stack}', a.env_name], config=vars(a))
    lc = config.Lagrangian
    t0 = time.time()
    train_c = Collector(agent, train_envs, ReplayBuffer(config.trainer.replay_size), act_space=act_space)
    test_c = Collector(agent, test_envs)
    offpolicy_trainer(agent, train_c, test_c, config.trainer.warmup_episode, config.trainer.epoch,
                      config.trainer.batch_size, config.trainer.grad_step_per_epoch,
                      config.trainer.collect_len_per_step, config.trainer.test_episode,
                      lc.constraint_threshold, None, os.path.join(out, 'ckpt'), None)
    train_c.close(); test_c.close()
    agent.save_model(out)

    rows, roll = evaluate(agent, env_fn, a.eval_episodes, seed=a.seed * 100 + 77)
    import csv
    with open(os.path.join(out, 'eval_episodes.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(out, 'eval_rollout.npz'), **roll)
    m = {k: float(np.mean([r[k] for r in rows])) for k in ['reward', 'cost', 'cost_hidden', 'cost_visible']}
    m['train_minutes'] = (time.time() - t0) / 60
    json.dump(m, open(os.path.join(out, 'eval_summary.json'), 'w'), indent=1)
    print('EVAL', tag, json.dumps(m))

    # ---- W&B: final evaluation with cost split + E2 latent probe
    from pilot.e2_probe import probe_rollout
    probes = probe_rollout(roll)
    for r in probes:
        m[f"probe_auc/{r['target']}/{r['input']}"] = r['test_auc']
    wandb.log({f'eval/{k}': v for k, v in m.items()})
    wandb.summary.update({f'eval/{k}': v for k, v in m.items()})
    wandb.log({'eval/episodes': wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows]),
               'eval/probes': wandb.Table(columns=list(probes[0]), data=[list(r.values()) for r in probes])})
    json.dump(probes, open(os.path.join(out, 'e2_probes.json'), 'w'), indent=1)
    wandb.finish()


if __name__ == '__main__':
    main()
