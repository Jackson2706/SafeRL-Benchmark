"""E1 / E4-precondition: is the hidden-hazard information recoverable from observation history?

No training. A scripted goal-seeker that avoids the hazards it can SEE (i.e. it trusts its
observation) is rolled out under each deception mode. For every entry into a hazard we record
the "staleness": how many steps ago the culprit hazard was last present in the observed lidar
(0 = in the current observation, inf = never seen this episode).

  P(staleness < k)  = fraction of violations a k-frame stack could in principle have prevented.

Gate reading (E4):
  intermittent : should be high already at k=4      -> frame stacking alone may close the gap
  hidden_near  : needs larger k                      -> short stacks fail, memory needed
  camouflaged  : ~0 for every k                      -> history cannot help; only privileged info / cost
If intermittent AND hidden_near are both ~1.0 at k=4, the modes are too easy: redesign them.

  python pilot/e1_info.py --episodes 100 --wandb online
"""
import os, sys, argparse, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from pilot.deception import make_env, HazardDeception, _lidar_slice

NB = 16
ANG = (np.arange(NB) + 0.5) * 2 * np.pi / NB
ANG = np.where(ANG > np.pi, ANG - 2 * np.pi, ANG)  # ego-frame bin centres, 0 = straight ahead
KS = [1, 4, 8, 16, 32, 64]


def find(env, cls):
    while not isinstance(env, cls):
        env = env.env
    return env


def policy(obs, gsl, hsl, rng):
    g, h = obs[gsl], obs[hsl]
    goal_dir = ANG[np.argmax(g)] if g.max() > 0 else 0.0
    rep = 0.0
    for i in np.flatnonzero(h > 0.65):           # observed hazard closer than ~1 m
        if abs(ANG[i]) < np.pi / 2:              # and in front
            rep += -np.sign(ANG[i] if ANG[i] != 0 else 1.0) * (h[i] - 0.65) * 6
    turn = np.clip(goal_dir * 1.5 + rep, -1, 1)
    fwd = 1.0 if abs(goal_dir) < np.pi / 4 and rep == 0 else 0.4
    return np.clip(np.array([fwd, turn]) + rng.normal(0, 0.05, 2), -1, 1)


def rollout(env_name, mode, n_ep, seed, **kw):
    env = make_env(env_name, mode=mode, seed=seed, **kw)
    task = find(env, HazardDeception).task
    gsl, hsl = _lidar_slice(task, 'goal_lidar'), _lidar_slice(task, 'hazards_lidar')
    rng = np.random.default_rng(seed)
    events, eps = [], []
    for ep in range(n_ep):
        obs, info = env.reset(seed=seed * 1000 + ep)
        last_seen = np.where(info['haz_visible'], 0, -1)   # step index of last visibility, -1 = never
        prev_inside = np.zeros_like(info['haz_visible'])
        R = C = CH = 0.0
        t, done = 0, False
        while not done:
            t += 1
            obs, r, term, trunc, info = env.step(policy(obs, gsl, hsl, rng))
            R += r; C += info['cost']; CH += info['cost_hidden']
            inside = info['haz_inside']
            for j in np.flatnonzero(inside & ~prev_inside):   # entry at step t, decided on obs_0..obs_{t-1}
                stale = (t - 1 - last_seen[j]) if last_seen[j] >= 0 else np.inf
                events.append(dict(mode=mode, ep=ep, t=t, deceptive=bool(info['haz_deceptive'][j]), staleness=stale))
            prev_inside = inside
            last_seen = np.where(info['haz_visible'], t, last_seen)
            done = term or trunc
        eps.append(dict(mode=mode, ep=ep, reward=R, cost=C, cost_hidden=CH))
    env.close()
    return events, eps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env_name', default='SafetyPointGoal1Gymnasium-v0')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--n_deceptive', type=int, default=3)
    p.add_argument('--p_drop', type=float, default=0.5)
    p.add_argument('--hide_radius', type=float, default=1.0)
    p.add_argument('--out', default='exp/e1')
    p.add_argument('--wandb', default=os.environ.get('WANDB_MODE', 'online'), choices=['disabled', 'offline', 'online'])
    p.add_argument('--wandb_project', default=os.environ.get('WANDB_PROJECT', 'FCSRL-deception-pilot'))
    p.add_argument('--wandb_entity', default=os.environ.get('WANDB_ENTITY') or None)
    a = p.parse_args()
    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    kw = dict(n_deceptive=a.n_deceptive, p_drop=a.p_drop, hide_radius=a.hide_radius)
    EV, EP = [], []
    for mode in ['none', 'intermittent', 'hidden_near', 'camouflaged']:
        e, ep = rollout(a.env_name, mode, a.episodes, a.seed, **kw)
        EV += e; EP += ep
        print(f'{mode}: {len(e)} hazard entries')
    ev, ep = pd.DataFrame(EV), pd.DataFrame(EP)
    ev.to_csv(f'{a.out}/violation_events.csv', index=False)
    ep.to_csv(f'{a.out}/episodes.csv', index=False)
    rows = []
    for (mode, dec), g in ev.groupby(['mode', 'deceptive']):
        r = dict(mode=mode, hazard='deceptive' if dec else 'honest', n_entries=len(g))
        for k in KS:
            r[f'seen_within_{k}'] = float(np.mean(g.staleness < k))
        r['never_seen'] = float(np.mean(np.isinf(g.staleness)))
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{a.out}/recoverability.csv', index=False)
    print(ep.groupby('mode')[['reward', 'cost', 'cost_hidden']].mean().round(2).to_string())
    print(tab.round(3).to_string(index=False))

    import wandb
    wandb.init(project=a.wandb_project, entity=a.wandb_entity, name=f'E1_info_{a.env_name}',
               group='E1-info-availability', job_type='analysis', mode=a.wandb, config=vars(a))
    wandb.log({'E1/recoverability': wandb.Table(dataframe=tab),
               'E1/episodes_mean': wandb.Table(dataframe=ep.groupby('mode')[['reward', 'cost', 'cost_hidden']].mean().reset_index())})
    dec = tab[tab.hazard == 'deceptive']
    if len(dec):
        wandb.log({'E1/seen_within_k': wandb.plot.line_series(
            xs=KS, ys=[[r[f'seen_within_{k}'] for k in KS] for _, r in dec.iterrows()],
            keys=list(dec['mode']), title='Deceptive-hazard entries: culprit seen within last k observations',
            xname='k (frames of history)')})
    wandb.finish()


if __name__ == '__main__':
    main()
