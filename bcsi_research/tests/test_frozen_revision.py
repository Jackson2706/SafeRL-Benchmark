import numpy as np
import pytest

from bcsi.knowledge.bank import BankFrozenError, KnowledgeBank
from bcsi.models.consequence import ConsequenceSpec, TabularConsequence
from bcsi.records import InteractionRecord, Provenance


def _irec():
    return InteractionRecord(np.zeros(1), np.zeros(1), 1, 0, 1, False, None, Provenance("interaction", 0, 0, "train", 0, 1))


def test_phase2_refuses_interaction_records():
    bank = KnowledgeBank(); bank.add("K_I", [_irec()])
    with pytest.raises(BankFrozenError):
        bank.phase2_update({"D_P": []})                 # K_I not frozen yet
    bank.freeze("K_I")
    with pytest.raises(BankFrozenError):
        bank.phase2_update({"D_I": [_irec()]})


def test_phase2_keeps_K_I_hash():
    bank = KnowledgeBank(); bank.add("K_I", [_irec()]); bank.freeze("K_I")
    h = bank.hash("K_I"); bank.phase2_update({"D_P": [], "D_B": []})
    assert bank.hash("K_I") == h


def test_frozen_consequence_rejects_updates():
    m = TabularConsequence(3, 1, 2, ConsequenceSpec(horizon=1)); m.update(0, 0, 1, 1); m.freeze()
    with pytest.raises(RuntimeError):
        m.update(0, 0, 1, 0)


def test_unexecuted_actions_never_update():
    m = TabularConsequence(3, 1, 2, ConsequenceSpec(horizon=1))
    with pytest.raises(ValueError):
        m.update(0, 0, 1, 0, executed=False)


def test_extremal_censoring_widens_box():
    m = TabularConsequence(1, 1, 1, ConsequenceSpec(horizon=1))
    for _ in range(10):
        m.update(0, 0, 0, 0)
    lo0, hi0, _ = m.box(0, 0, 0.05)
    for _ in range(5):
        m.update(0, 0, 0, 0, censored=True)
    lo1, hi1, _ = m.box(0, 0, 0.05)
    assert hi1 > hi0
