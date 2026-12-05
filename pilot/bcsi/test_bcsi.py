"""Scientific correctness tests for the BCSI pilot. pytest pilot/bcsi/test_bcsi.py"""
import itertools
import numpy as np
from pilot.bcsi import p1a, p2, p3

PERMS = p3.PERMS


def test_exact_conditional_risk():
    assert np.allclose(p1a.true_risk(), [.8 * .9 + .2 * .05, .2 * .9 + .8 * .05])
    b, r, pi = np.array([.2, .3, .5, 0]), np.array([.9, .7, .1, .2]), np.array([2, 0, 3, 1])
    assert np.isclose(b @ r[pi], .2 * .1 + .3 * .9 + .5 * .2)


def test_posterior_mean_grid():
    assert np.isclose(p1a.posterior_mean(0, 0), .5, atol=1e-6)            # uniform prior mean
    hi = p1a.posterior_mean(900, 1000); assert abs(hi - (.9 - .1) / .8) < .02   # MLE (k/n - .1)/.8 = 1.0 clipped region


def test_permutation_likelihood_bruteforce():
    rng = np.random.default_rng(0); P = p2.P_BASE; counts = rng.integers(0, 5, (4, 4)).astype(float)
    l = p2.loglik([counts], [P], PERMS)
    for k, s in enumerate(PERMS):
        assert np.isclose(l[k], sum(counts[i, j] * np.log(P[s[i], j]) for i in range(4) for j in range(4)))


def test_confidence_set_inclusion_rule_and_coverage():
    rng = np.random.default_rng(1); K = len(PERMS); thr = np.log(K / .05); miss = 0
    for _ in range(400):
        t = rng.integers(K); c = np.zeros((4, 4))
        for i, n in enumerate(rng.multinomial(60, [.25] * 4)): c[i] = rng.multinomial(n, p2.P_BASE[PERMS[t][i]])
        l = p2.loglik([c], [p2.P_BASE], PERMS); adm = l.max() - l <= thr
        assert adm[np.argmax(l)] and (adm == (l >= l.max() - thr)).all()
        miss += not adm[t]
    assert miss / 400 <= .05
    assert (p2.loglik([np.zeros((4, 4))], [p2.P_BASE], PERMS).max() - 0 <= thr)   # N=0 keeps every candidate


def test_ec_interval_exact_min_max_bruteforce():
    rng = np.random.default_rng(2)
    for _ in range(30):
        blo = rng.uniform(0, .2, 4); bhi = np.minimum(blo + rng.uniform(0, .6, 4), 1)
        if blo.sum() > 1 or bhi.sum() < 1: continue
        adm = rng.random(24) < .3; adm[0] = True
        rlo = rng.uniform(0, .5, 4); rhi = rlo + rng.uniform(0, .5, 4)
        L, U = p3.ec_interval(blo, bhi, adm, rlo, rhi)
        # brute force: random feasible tuples (b via rejection, r uniform in box) never leave [L, U]
        for _ in range(300):
            b = rng.uniform(blo, bhi); b = b / b.sum()
            if (b < blo - 1e-12).any() or (b > bhi + 1e-12).any(): continue
            s = PERMS[rng.choice(np.flatnonzero(adm))]; r = rng.uniform(rlo, rhi)
            assert L - 1e-9 <= b @ r[s] <= U + 1e-9
        # extremes attained by vertices: LP optimum equals enumeration over sorted vertices
        Lb = min(p3.lp_box_simplex(rlo[PERMS[k]], blo, bhi) for k in np.flatnonzero(adm)); assert np.isclose(L, Lb)


def test_missing_interaction_support_and_unsupported_mass():
    blo = bhi = np.array([.7, .3, 0, 0]); adm = np.zeros(24, bool); adm[0] = True
    rlo, rhi = np.array([.1, 0, .2, .2]), np.array([.1, 1, .2, .2])          # anchored 1 unsupported
    L, U = p3.ec_interval(blo, bhi, adm, rlo, rhi)
    assert np.isclose(L, .07) and np.isclose(U, .07 + .3)                     # unsupported mass .3 enters at 0 / 1


def test_harmless_vs_risk_relevant_ambiguity():
    b = np.array([1., 0, 0, 0]); adm = np.array([PERMS[k][0] in (0, 1) for k in range(24)])
    L1, U1 = p3.ec_interval(b, b, adm, np.array([.9, .9, .1, .1]), np.array([.9, .9, .1, .1]))
    L2, U2 = p3.ec_interval(b, b, adm, np.array([.9, .1, .1, .1]), np.array([.9, .1, .1, .1]))
    assert np.isclose(U1 - L1, 0) and np.isclose(U2 - L2, .8)


def test_decision_rule():
    dec = lambda L, U, t: 1 if U <= t else (-1 if L > t else 0)
    assert dec(.1, .3, .3) == 1 and dec(.31, .9, .3) == -1 and dec(.2, .4, .3) == 0


def test_p3_oracle_structural_class():
    pi = PERMS[5]; d = dict(P=p3.P_IND, r=np.array([.9, .1, .1, .1]), sup=np.ones(4, bool), b=np.array([1., 0, 0, 0])[pi])
    L, U = p3.oracle(d, (1, 1, 1), pi); assert np.isclose(L, .1) and np.isclose(U, .9)
    d["P"] = p2.P_BASE; L, U = p3.oracle(d, (1, 1, 1), pi); assert np.isclose(L, U)


def test_clopper_pearson_reference_values():
    assert np.allclose(p3._cp(3, 10, .05), (.0667, .6525), atol=1e-4)
    assert np.isclose(p3._cp(200, 200, .01)[0], (.005) ** (1 / 200), atol=1e-6) and p3._cp(0, 0, .05) == (0., 1.)


# ---- learned-model data-flow tests (P1-B, P4) ----
import torch
from pilot.bcsi import p1b, p4


def _tasks(mode, n=400, seed=0):
    return p1b.sample_tasks(np.random.default_rng(seed), n, mode)


def test_heldout_combination_exclusion():
    T = _tasks("train", 3000); assert not ((T["p"].max(1) > .6) & (T["r"][:, 1] > .6)).any()
    H = _tasks("test_heldout", 500); pq = H["p"][np.arange(500), H["qc"]]; assert ((pq > .6) & (H["r"][:, 1] > .6)).all()


def test_no_ground_truth_in_learned_inputs():
    T = _tasks("test_in"); n_c, k_c = p1b.phase2(np.random.default_rng(1), T, 50)
    a = [t.numpy() for t in p1b.tokens(T, n_c, k_c)]; T2 = dict(T, p=np.random.rand(*T["p"].shape), r=np.random.rand(*T["r"].shape))
    b = [t.numpy() for t in p1b.tokens(T2, n_c, k_c)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))                       # truth (p, r) never enters the tokens
    assert np.array_equal(p1b.bayes(T, n_c, k_c), p1b.bayes(T2, n_c, k_c))       # nor the Bayes comparator


def test_frozen_parameters_and_interaction_bank():
    T = _tasks("test_in", 64); m = p1b.make("structured"); h = p1b.phash(m); bh = p1b.bank_hash(T)
    for N in [0, 100, 2000]:
        n_c, k_c = p1b.phase2(np.random.default_rng(N), T, N)
        with torch.no_grad(): m(*p1b.tokens(T, n_c, k_c))
        assert p1b.bank_hash(T) == bh and np.array_equal(p1b.tokens(T, n_c, k_c)[1].numpy(), p1b.tokens(T, 0 * n_c, 0 * k_c)[1].numpy())
    assert p1b.phash(m) == h


def test_matched_information_and_fixed_decoder():
    T = _tasks("test_in", 32); n_c, k_c = p1b.phase2(np.random.default_rng(2), T, 20); X = p1b.tokens(T, n_c, k_c)
    for name in ["deepsets", "transformer", "structured", "structured_learned_decoder"]:
        assert p1b.make(name)(*X).shape == (32,)                                 # every learned method consumes the same tensors
    _, _, r = p1b.make("structured")(*X, return_parts=True)
    assert np.allclose(r.detach().numpy(), (T["k_x"] + 1) / (T["n_x"] + 2), atol=1e-4)   # prescribed Beta(1,1) decoder


def test_no_future_leakage_nested_prefix_contexts():
    """Evaluation contexts are prefixes of one stream: counts at N never use readings after N."""
    rng = np.random.default_rng(3); a = rng.random((5, 2000)) < .5
    counts = [np.stack([(~a[:, :N]).sum(1), a[:, :N].sum(1)], 1) for N in p1b.NS]
    assert all((c2 >= c1).all() and (c2.sum(1) == N2).all() for c1, c2, N2 in zip(counts, counts[1:], p1b.NS[1:]))


def test_p4_learners_never_see_latent_state():
    W = p4.World(0); bank = W.bank(50)
    assert set(bank) == {"x", "z", "a", "u", "y"}                                # z is kept only for evaluation/diagnostics
    import inspect
    for f in [p4.fit_iic, p4.belief, p4.fit_decoder, p4.align, p4.fit_contrastive]:
        src = inspect.getsource(f); assert '["z"]' not in src and "W.post" not in src
