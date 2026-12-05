"""B13-LR must be numerically identical to finite BCSI (equivalence control, C1 revision)."""
import numpy as np

from bcsi.alignment.likelihood import NoiseModel
from bcsi.baselines.statistical import b13_lr
from bcsi.pipeline import FiniteBCSI, FiniteBCSIConfig


def test_b13_lr_parity(rng):
    M = 4; P = 0.8 * np.eye(M) + 0.2 / M; noise = NoiseModel.from_matrix(P)
    for _ in range(10):
        bc = rng.multinomial(100, rng.dirichlet(np.ones(M)))
        br = rng.integers(0, 20, size=(M, M)).astype(float)
        cons = {0: (rng.integers(0, 30, size=M), np.full(M, 30))}
        a = b13_lr(bc, br, noise, cons, 0.05, 0.3)[0]
        b, _ = FiniteBCSI(FiniteBCSIConfig(M=M, delta=0.05, filter={"tau": 0.3}), noise).infer(bc, br, cons)
        assert (a.lo, a.hi, a.point) == (b[0].lo, b[0].hi, b[0].point)
