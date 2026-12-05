"""python -m pytest -q pilot/rq3"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings('ignore')
import numpy as np, yaml, torch, pytest

from fcsrl.agent import TD3LagReprAgent
from fcsrl.data import Batch, Collector, ReplayBuffer
from fcsrl.env import VectorEnv
from fcsrl.utils import MeanStdNormalizer, dict2attr, to_numpy, set_seed
from pilot.deception import HazardDeception, _lidar_slice
from pilot.rq3.envs import make_env_rq3
from pilot.rq3.agents import RQ3Agent, ALGOS
from pilot.rq3.train_rq3 import PRIV_KEYS

ENV = 'SafetyPointGoal1Gymnasium-v0'


def _inner(env):
    while not isinstance(env, HazardDeception):
        env = env.env
    return env


def test_alignment_and_realizable():
    env = make_env_rq3(ENV, mode='hidden_near', seed=0, real_window=16)
    o, info = env.reset(seed=0)
    prev_true, prev_real = info['true_haz_lidar'], _inner(env).last_real
    for t in range(300):
        o, r, te, tr, info = env.step(env.action_space.sample())
        assert np.allclose(info['true_haz_lidar_obs'], prev_true)
        assert np.allclose(info['real_haz_lidar_obs'], prev_real)
        sl = _inner(env).sl
        # observed <= realizable <= true  (lidar is a max over hazards)
        assert np.all(o[sl] <= info['real_haz_lidar'] + 1e-6)
        assert np.all(info['real_haz_lidar'] <= info['true_haz_lidar'] + 1e-6)
        prev_true, prev_real = info['true_haz_lidar'], info['real_haz_lidar']
        if te or tr:
            o, info = env.reset(); prev_true, prev_real = info['true_haz_lidar'], _inner(env).last_real
    env = make_env_rq3(ENV, mode='none', seed=0, frame_stack=4)
    o, info = env.reset(seed=0)
    for t in range(50):
        o, r, te, tr, info = env.step(env.action_space.sample())
        fd = o.shape[0] // 4
        assert np.allclose(o[3 * fd:][_inner(env).sl], info['true_haz_lidar'])


def _make(algo, K=4, n=2):
    cfg = yaml.safe_load(open('hyper_params/TD3Repr_Lag.yaml'))
    cfg['misc'] = dict(seed=0, test=False); cfg['network']['repr_type'] = 'FCSRL'
    config = dict2attr(cfg)
    env_fn = lambda s: make_env_rq3(ENV, mode='hidden_near', seed=s, frame_stack=K, real_window=K)
    p = env_fn(0); e = _inner(p)
    config.network.s_dim = int(np.prod(p.observation_space.shape))
    config.network.a_dim = 2
    config.agent.action_range = [-1.0, 1.0]
    set_seed(0)
    agent = RQ3Agent(config, MeanStdNormalizer(), int(np.prod(e.observation_space.shape)), K,
                     _lidar_slice(e.task), **ALGOS[algo])
    col = Collector(agent, VectorEnv([lambda i=i: env_fn(i) for i in range(n)]), ReplayBuffer(5000),
                    act_space=p.action_space, store_keywords=PRIV_KEYS)
    return agent, col, p


@pytest.mark.parametrize('algo', list(ALGOS))
def test_learn_step_and_no_leak(algo):
    agent, col, env = _make(algo)
    col.collect(n_episode=2, random=True)
    batch, idx = col.sample(32)
    m = agent.learn(agent.process_fn(batch, col.replay, idx))
    assert all(np.isfinite(v) for v in m.values()), m
    if ALGOS[algo].get('teacher_key'):
        assert 'loss/teacher_feasi' in m
    # no-leak: evaluation actions depend only on obs. Scramble every privileged array in the
    # replay and in the env info; the deterministic action for the same obs must not change.
    agent.train(False)
    o, info = env.reset(seed=1)
    a1 = to_numpy(agent(Batch(obs=agent.obs_normalizer(o[None])), add_noise=False)[0].act)
    for k in PRIV_KEYS:
        if hasattr(col.replay, k):
            setattr(col.replay, k, np.random.randn(*getattr(col.replay, k).shape).astype(np.float32))
    a2 = to_numpy(agent(Batch(obs=agent.obs_normalizer(o[None])), add_noise=False)[0].act)
    assert np.array_equal(a1, a2)
    # and the actor / encoder have no privileged input: forward never reads batch keys other than obs
    b = Batch(obs=agent.obs_normalizer(o[None]), **{k: np.random.randn(1, 16) for k in PRIV_KEYS})
    a3 = to_numpy(agent(b, add_noise=False)[0].act)
    assert np.array_equal(a1, a3)
    col.close()
