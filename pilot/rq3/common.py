"""Shared RQ3 pieces: history encoder and privileged-observation builder (spec R0)."""
import numpy as np
import torch
import torch.nn as nn
from fcsrl.network.utils import MLP
from fcsrl.network.representation import AvgL1Norm
from fcsrl.utils import to_tensor


class HistoryEncoder(nn.Module):
    """Same interface as fcsrl.network.Encoder (zs, zsa) but over a K-frame stack.

    Input (B, K*frame_dim), oldest frame first. Per-frame MLP -> 1-layer GRU -> Linear -> AvgL1Norm.
    use_gru=False gives an MLP over the flat stack (= FCSRL with frame stacking).
    """

    def __init__(self, frame_dim, K, a_dim, z_dim, zsa_out_dim, hidden_dims=(256, 256), use_gru=True):
        super().__init__()
        self.frame_dim, self.K, self.use_gru = frame_dim, K, use_gru
        if use_gru:
            self.frame_net = nn.Sequential(nn.Linear(frame_dim, 256), nn.SiLU())
            self.gru = nn.GRU(256, 256, num_layers=1, batch_first=True)
            self.out = nn.Linear(256, z_dim)
        else:
            self.zs_net = MLP(frame_dim * K, list(hidden_dims), z_dim)
        self.zsa_net = MLP(z_dim + a_dim, list(hidden_dims), zsa_out_dim)

    def zs(self, s):
        s = to_tensor(s)
        if not self.use_gru:
            return AvgL1Norm(self.zs_net(s))
        B = s.shape[0]
        x = self.frame_net(s.reshape(B, self.K, self.frame_dim))
        _, h = self.gru(x)
        return AvgL1Norm(self.out(h[-1]))

    def zsa(self, zs, a):
        a = to_tensor(a)
        return self.zsa_net(torch.cat([zs, a], 1))


def priv_obs(obs_flat, lidar, frame_dim, lidar_slice, K):
    """Copy of the stacked obs with the hazard lidar of the LATEST frame replaced by `lidar`.
    Training losses only."""
    out = np.array(obs_flat, dtype=np.float32, copy=True)
    off = (K - 1) * frame_dim
    out[..., off + lidar_slice.start: off + lidar_slice.stop] = lidar
    return out
