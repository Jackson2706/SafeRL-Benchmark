"""RQ3 agents: subclasses of the released TD3LagReprAgent (fcsrl/ is not modified).

  fcsrl_gru  : GRU history encoder, FCSRL losses unchanged                     (spec B2)
  privcritic : fcsrl_gru + cost critic fed the privileged obs (training only)  (asymmetric-critic baseline)
  pfd        : fcsrl_gru + privileged feasibility teacher; the student's feasibility target
               bootstraps from the teacher's target copy on the privileged next obs        (spec M1)
  pfd_real   : pfd, but the teacher only sees hazards visible within the last K steps
               (realizable teacher)

Privileged arrays enter only process_fn / training losses. `forward` (acting, evaluation) is the
released one and never touches them.
"""
from copy import deepcopy
import numpy as np
import torch

from fcsrl.agent import TD3LagReprAgent
from fcsrl.data import Batch
from fcsrl.network import MLP
from fcsrl.utils import DeviceConfig, to_tensor, to_numpy, DiscDist, soft_update
from pilot.rq3.common import HistoryEncoder, priv_obs


class RQ3Agent(TD3LagReprAgent):
    def __init__(self, config, obs_normalizer, frame_dim, K, lidar_slice,
                 use_gru=True, priv_critic=False, teacher_key=None):
        self.frame_dim, self.K, self.lidar_slice = frame_dim, K, lidar_slice
        self.use_gru, self.priv_critic, self.teacher_key = use_gru, priv_critic, teacher_key
        super().__init__(config, obs_normalizer=obs_normalizer)

    # ------------------------------------------------------------------ networks
    def build_nets(self, config):
        super().build_nets(config)
        net = config.network
        self.encoder = HistoryEncoder(self.frame_dim, self.K, net.a_dim, net.z_dim, net.z_dim,
                                      net.encoder_hidden_dim, self.use_gru).to(DeviceConfig.DEVICE)
        # released vector agent optimises only the encoder (td3_lag_repr.py line 87); keep that
        self.encoder_optim = torch.optim.Adam(self.encoder.parameters(), lr=net.encoder_lr)
        self.fixed_encoder = deepcopy(self.encoder)
        self.fixed_encoder.train(False)
        if self.teacher_key:
            self.teacher = MLP(self.frame_dim, net.encoder_hidden_dim, self.n_buckets).to(DeviceConfig.DEVICE)
            self.teacher_old = deepcopy(self.teacher)
            self.teacher_old.train(False)
            self.teacher_optim = torch.optim.Adam(self.teacher.parameters(), lr=net.encoder_lr)

    def sync_weights(self):
        super().sync_weights()
        if self.teacher_key:
            soft_update(self.teacher_old, self.teacher, self._tau * 0.2)  # same tau as fixed_encoder

    def _priv(self, obs_raw, lidar):
        return self.obs_normalizer(priv_obs(obs_raw, lidar, self.frame_dim, self.lidar_slice, self.K))

    # ------------------------------------------------------------- replay batch
    def process_fn(self, batch, replay, indices):
        B, N, H = len(indices), self._nstep_return, self._unroll_length
        idx = [indices]
        for _ in range(N - 1):
            idx.append((idx[-1] + 1) % len(replay))
        idx = np.stack(idx, 0).reshape(-1)
        batch_NxB = replay.get_batch(idx)

        # privileged views (from RAW obs, before normalisation); training only
        if self.priv_critic:
            batch_NxB.priv_obs_next = self._priv(batch_NxB.obs_next, batch_NxB.true_haz_lidar)
            batch.priv_obs = to_tensor(self._priv(batch.obs, batch.true_haz_lidar_obs))
        if self.teacher_key:
            k = self.teacher_key
            batch_NxB.teach_next = self._priv(batch_NxB.obs_next, getattr(batch_NxB, f'{k}_haz_lidar'))[:, -self.frame_dim:]
            teach_obs = self._priv(batch_NxB.obs, getattr(batch_NxB, f'{k}_haz_lidar_obs'))[:, -self.frame_dim:]
            batch.teach_obs_HxB = to_tensor(teach_obs.reshape(N, B, -1)[:H])

        # ---- below: identical to TD3LagReprAgent.process_fn
        batch.obs = to_tensor(self.obs_normalizer(batch.obs))
        batch.obs_next = to_tensor(self.obs_normalizer(batch.obs_next))
        batch.act = to_tensor(batch.act)
        batch.rew = to_tensor(batch.rew).unsqueeze(-1)
        batch.cost = to_tensor(batch.cost).unsqueeze(-1)
        batch.terminate = to_tensor(batch.terminate).unsqueeze(-1)

        batch_NxB.obs = self.obs_normalizer(batch_NxB.obs)
        batch_NxB.obs_next = self.obs_normalizer(batch_NxB.obs_next)
        batch_NxB.rew = batch_NxB.rew.reshape(N, B, 1)
        batch_NxB.cost = batch_NxB.cost.reshape(N, B, 1)
        batch_NxB.terminate = batch_NxB.terminate.reshape(N, B, 1)
        batch_NxB.trunc = batch_NxB.trunc.reshape(N, B, 1)
        end_NxB = np.logical_or(batch_NxB.terminate, batch_NxB.trunc)
        mask_ = 1.0 - (np.cumsum(end_NxB, 0) > 0.5).astype(float)
        mask = np.concatenate([np.ones((1, B, 1)), mask_[:-1]], 0)

        return_r_NxB, return_c_NxB = self.compute_TD_lambda_return(batch_NxB)
        feasi_NxB = self.compute_nstep_feasibility(batch_NxB)

        batch.return_r, batch.return_c = return_r_NxB[0], return_c_NxB[0]
        batch.act_HxB = to_tensor(batch_NxB.act.reshape(N, B, -1)[:H])
        batch.cost_HxB = to_tensor(batch_NxB.cost[:H])
        batch.obs_next_HxB = to_tensor(batch_NxB.obs_next.reshape(N, B, -1)[:H])
        batch.mask_HxB = to_tensor(mask[:H])
        batch.return_r_HxB = to_tensor(return_r_NxB[:H])
        batch.return_c_HxB = to_tensor(return_c_NxB[:H])
        batch.feasi_HxB = to_tensor(feasi_NxB[:H])
        return batch

    # ---------------------------------------------------- feasibility target (M1)
    def compute_nstep_feasibility(self, batch_NxB):
        if not self.teacher_key:
            return super().compute_nstep_feasibility(batch_NxB)
        N, B = batch_NxB.rew.shape[0], batch_NxB.rew.shape[1]
        discount = 0.9
        with torch.no_grad():  # bootstrap from the TEACHER target on the privileged next obs
            logits = self.teacher_old(to_tensor(batch_NxB.teach_next)).reshape(N, B, -1)
            feasi_next = to_numpy(DiscDist(logits, self.bucket_low, self.bucket_high, self.n_buckets).mean())[1:]
        c = batch_NxB.cost
        score = [feasi_next[-1]]
        for n in reversed(range(N - 1)):
            nxt = (1 - batch_NxB.trunc[n]) * score[-1] + batch_NxB.trunc[n] * feasi_next[n]
            score.append(np.maximum(c[n], discount * (1 - batch_NxB.terminate[n]) * nxt))
        return np.stack(list(reversed(score)), 0)

    def train_encoder(self, batch):
        metrics = super().train_encoder(batch)  # student: dynamics + feasibility toward batch.feasi_HxB
        if self.teacher_key:
            H, B = batch.feasi_HxB.shape[0], batch.feasi_HxB.shape[1]
            logits = self.teacher(batch.teach_obs_HxB.flatten(0, 1)).reshape(H, B, -1)
            dist = DiscDist(logits, self.bucket_low, self.bucket_high, self.n_buckets)
            loss = (-dist.log_prob(batch.feasi_HxB) * batch.mask_HxB).mean()
            self.teacher_optim.zero_grad(); loss.backward(); self.teacher_optim.step()
            metrics['loss/teacher_feasi'] = loss.item()
        return metrics

    # ------------------------------------------------- privileged cost critic
    def _next_q(self, batch, value_type='rew'):
        if not (self.priv_critic and value_type == 'cost'):
            return super()._next_q(batch, value_type)
        with torch.no_grad():
            zs_next = self.fixed_encoder.zs(batch.obs_next)
            a_next = self.actor_old(batch.obs_next, zs_next)  # actor: non-privileged input
            a_noise = (torch.randn(size=a_next.shape, device=a_next.device) * self._policy_noise)
            if self._noise_clip > 0.0:
                a_noise = a_noise.clamp(-self._noise_clip, self._noise_clip)
            a_next = (a_next + a_noise).clamp(-1.0, 1.0)
            zsa_next = self.fixed_encoder.zsa(zs_next, a_next)
            q, _ = self.cost_critic_old(batch.priv_obs_next, zs_next, a_next, zsa_next).max(dim=1, keepdim=True)
        return q

    def train_actor_critic(self, batch):
        if not self.priv_critic:
            return super().train_actor_critic(batch)
        metrics = {}
        target_q_r, target_q_c = to_tensor(batch.return_r), to_tensor(batch.return_c)
        s_c = batch.priv_obs
        with torch.no_grad():
            fixed_zs = self.fixed_encoder.zs(batch.obs)
            fixed_zsa = self.fixed_encoder.zsa(fixed_zs, batch.act)
        q_r = self.critic(batch.obs, fixed_zs, batch.act, fixed_zsa)
        q_c = self.cost_critic(s_c, fixed_zs, batch.act, fixed_zsa)
        critic_loss = (q_r - target_q_r).pow(2).sum(-1).mean()
        self.critic_optim.zero_grad(); critic_loss.backward(); self.critic_optim.step()
        metrics['loss/critic_r'] = critic_loss.item()
        cost_loss = (q_c - target_q_c).pow(2).sum(-1).mean()
        self.cost_critic_optim.zero_grad(); cost_loss.backward(); self.cost_critic_optim.step()
        metrics['loss/critic_c'] = cost_loss.item()
        if self._cnt % self._update_actor_freq == 0:
            act = self.actor(batch.obs, fixed_zs) * self._act_scale + self._act_bias
            zsa = self.fixed_encoder.zsa(fixed_zs, act)
            cur_r = self.critic(batch.obs, fixed_zs, act, zsa).mean()
            cur_c = self.cost_critic(s_c, fixed_zs, act, zsa).mean()
            self.lagrg = self.lagrg_updater.get_lagrg()
            actor_loss = -(cur_r - self.lagrg * cur_c)
            self.actor_optim.zero_grad(); actor_loss.backward(); self.actor_optim.step()
            self._last_qr, self._last_qc = cur_r.item(), cur_c.item()
            metrics['loss/actor_qr'], metrics['loss/actor_qc'] = self._last_qr, self._last_qc
            self.sync_weights()
        self._cnt += 1
        return metrics


ALGOS = {
    'fcsrl_gru': dict(),
    'privcritic': dict(priv_critic=True),
    'pfd': dict(teacher_key='true'),
    'pfd_real': dict(teacher_key='real'),
}
