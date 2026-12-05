"""E0 gradient-path / causality / reset checks for train.py."""
import torch
from pilot.hsdl.train import RecurrentRepr, risk_both
from pilot.hsdl.env import make_groups


def _grad_o0(W, which):
    torch.manual_seed(0)
    g = make_groups(4, seed=0); L = g["L"]
    o = torch.tensor(g["obs"]).flatten(0, 1).requires_grad_(True)
    m = RecurrentRepr(o.shape[-1])
    z = m.encode(o, W)
    if which == "base":
        loss = risk_both(m.risk, z[:, -1]).sum()
    else:
        ctx = m.context(o)
        loss = risk_both(m.hind, torch.cat([z[:, 2:L - 1], ctx[:, 2:L - 1]], -1)).sum()
    loss.backward()
    return o.grad[:, :3].abs().sum().item()   # gradient reaching the evidence steps


def test_gradient_paths():
    assert _grad_o0(10, "base") == 0.0          # truncated: decision loss cannot reach evidence
    assert _grad_o0(10, "hind") > 0             # hindsight checkpoints can
    assert _grad_o0(23, "base") > 0             # full BPTT: it can


def test_causal_and_reset():
    torch.manual_seed(0)
    g = make_groups(3, seed=1)
    o = torch.tensor(g["obs"]).flatten(0, 1)
    m = RecurrentRepr(o.shape[-1]).eval()
    z = m.encode(o, 23)
    o2 = o.clone(); o2[:, 10:] = torch.randn_like(o2[:, 10:])      # change the future
    assert torch.allclose(m.encode(o2, 23)[:, :10], z[:, :10])     # past latents unchanged
    # reset per episode: encoding an episode alone equals encoding it within a batch
    assert torch.allclose(m.encode(o[2:3], 23), z[2:3], atol=1e-6)
    # context c_t depends only on o_{t+1..}: changing o_t leaves c_t unchanged
    c = m.context(o); o3 = o.clone(); o3[:, 5] += 1
    assert torch.allclose(m.context(o3)[:, 5:], c[:, 5:]) and not torch.allclose(m.context(o3)[:, 4], c[:, 4])
