"""Experiment H tests (PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH= python -m pytest pilot/hsdl/test_sct.py)."""
import itertools
import numpy as np, torch
from pilot.hsdl import sct_env as V
from pilot.hsdl import sct_mw as W
from pilot.hsdl.env import make_sod, SOD_R
from pilot.hsdl.sod import DEV


def brute(w, s, k, g, m, ev):
    """Enumerate X and onset f explicitly."""
    pi = V.sig(w["beta0"] + w["a"][s] + w["b"][k]); num = den = 0.
    for x in (0, 1):
        p = w["rho"][g] if x else w["eps"][g]
        for f in range(V.E + 1):
            l = (pi if x else 1 - pi) / (V.E + 1)
            for t in range(V.E):
                l *= (p if ev[t] else 1 - p) if t < f else (0. if ev[t] else 1.)
            num += l * x; den += l
    b = num / den; r = w["r"][m]
    return (1 - b) * r[0] + b * r[1]


def test_1_exact_risk_vs_enumeration_and_sod():
    w = V.sample_world(3); ep = V.episodes(w, 300, V.ALL, 1)
    for i in range(300):
        assert np.allclose(ep["q"][i], brute(w, ep["s"][i], ep["k"][i], ep["sg"][i], ep["m"][i], ep["ev"][i]), atol=1e-6)
    sod = dict(beta0=np.log(.1 / .9), a=np.r_[0, np.log(3 / 7) - np.log(1 / 9), 0], b=np.r_[0, np.log(7 / 3) - np.log(1 / 9), 0],
               rho=np.array([.6, .6]), eps=np.array([.15, .15]), r=np.stack([np.stack([SOD_R[0], SOD_R[1]])] * 2), joint_mult=None)
    d = make_sod(500, D=2, seed=1)
    q, _ = V.risk(sod, d["cue"][:, 0], d["cue"][:, 1], np.zeros(500, int), np.zeros(500, int), d["e"][:, :3].astype(bool))
    assert np.allclose(q, d["q"][:, -1], atol=1e-5)


def test_2_split_disjointness():
    seeds = {sp: {s * 1_000_000 + W.WSEED[sp] + i for s in range(5) for i in range(W.NW[sp])} for sp in W.NW}
    assert not (seeds["train"] & seeds["dev"]) and not (seeds["train"] & seeds["test"]) and not (seeds["dev"] & seeds["test"])
    h0 = [1000, 3000, 7000, 7100, 8000, 900000, 950000]
    assert len({b + s for b in h0 for s in range(5)}) == len(h0) * 5


def test_3_context_sources_disjoint_from_queries():
    c = W.build_world("train", 0, 0, False)
    assert set(c["q_ids"][:, 1]) == {30} and not np.isin(c["frag_ids"][c["fmask"], 1], [30]).any()   # different streams


def test_4_no_future_leakage_recurrent_local():
    net = W.Net("learned", "none", "none", 19, 23).to(DEV); x = torch.randn(4, 23, 19, device=DEV)
    z1 = net.rr.encode(x, 23); x2 = x.clone(); x2[:, 10:] += 5; z2 = net.rr.encode(x2, 23)
    assert torch.allclose(z1[:, :10], z2[:, :10], atol=1e-6)


def test_5_no_hidden_state_in_inputs():
    w = V.sample_world(1); ep = V.episodes(w, 200, V.ALL, 2); ep2 = dict(ep, X=~ep["X"], y=~ep["y"], V=~ep["V"], f=ep["f"] * 0)
    assert np.array_equal(V.controlled(ep), V.controlled(ep2)) and np.array_equal(V.full_obs(ep, 5, 4, 0), V.full_obs(ep2, 5, 4, 0))


def _ctx_batch(n_tok=12):
    c = W.build_world("dev", 0, 0, False); d = W.to_dev(W.stack([c]))
    return {k: d[k] for k in ("tok", "tmask", "slot", "frag", "fmask")} | {"u": d["q_u"], "feat": d["q_feat"]}


def test_6_7_padding_masks_and_permutation_invariance():
    b = _ctx_batch()
    for agg in ("deepsets", "xattn", "sct", "qpool"):
        torch.manual_seed(0); net = W.Net("controlled", "stats", agg, 19, 23).to(DEV).eval()
        with torch.no_grad():
            r0 = net(b)[0]; b2 = dict(b); tok = b["tok"].clone(); tok[~b["tmask"]] = torch.randn_like(tok[~b["tmask"]]); b2["tok"] = tok
            assert torch.allclose(r0, net(b2)[0], atol=1e-5), agg                       # padded values are ignored
            n = int(b["tmask"].sum()); p = torch.cat([torch.randperm(n), torch.arange(n, W.TMAX)]).to(DEV)
            b3 = dict(b, tok=b["tok"][:, p], tmask=b["tmask"][:, p], slot=b["slot"][:, p])
            assert torch.allclose(r0, net(b3)[0], atol=1e-4), agg
    net = W.Net("controlled", "stats", "concat", 19, 23).to(DEV).eval()                # canonical slots: order-free by construction
    with torch.no_grad():
        n = int(b["tmask"].sum()); p = torch.cat([torch.randperm(n), torch.arange(n, W.TMAX)]).to(DEV)
        assert torch.allclose(net(b)[0], net(dict(b, tok=b["tok"][:, p], tmask=b["tmask"][:, p], slot=b["slot"][:, p]))[0], atol=1e-5)


def test_8_bank_update_counts():
    w = V.sample_world(2); b1 = V.episodes(w, 300, V.TRAIN, 2, "explore", (1., 1.), 1); b2 = V.episodes(w, 500, V.TRAIN, 2, "strict", (.5, .5), 6)
    s1, s2, s12 = V.bank_stats(b1), V.bank_stats(b2), V.bank_stats(V.concat_eps(b1, b2))
    for k, v in s12.items():
        assert v["n"] == s1.get(k, {"n": 0})["n"] + s2.get(k, {"n": 0})["n"]
    assert not any(k[0] == "inter" for k in s2)                                      # strict Phase II: no outcome tokens


def test_9_frozen_parameters_under_bank_updates():
    class A: seed = 0; ctx = "stats"; D = 20; ddim = 8
    net = W.Net("controlled", "stats", "sct", 19, 23).to(DEV); sd = {k: v.clone() for k, v in net.state_dict().items()}
    W.run_H5(net, A, False, 2, ns=(0, 100))
    assert all(torch.equal(sd[k], v) for k, v in net.state_dict().items())


def test_10_heldout_exclusion():
    heldout = set(V.GROUPS["D1"] + V.GROUPS["D2"] + V.GROUPS["T1"] + V.GROUPS["T2"])
    assert not heldout & set(V.TRAIN) and len(V.TRAIN) == 7 * 4 - 2
    for i in range(20):
        c = W.build_world("train", i, 1, False)
        combos = set(map(tuple, np.c_[c["q_u"][:, :3].argmax(1), c["q_u"][:, 3:6].argmax(1), c["q_u"][:, 6:8].argmax(1), c["q_u"][:, 8:10].argmax(1)]))
        assert not combos & heldout
        pr = c["tok"][c["tmask"] & (c["tok"][:, 0] == 1)]
        cells = set(map(tuple, np.c_[pr[:, 4:7].argmax(1), pr[:, 7:10].argmax(1)]))
        assert not cells & {V.D1_CUE, V.T1_CUE} and V.cue_identified(list(cells))
        fr = c["frag"][c["fmask"]]
        assert not set(map(tuple, np.c_[fr[:, :3].argmax(1), fr[:, 3:6].argmax(1)])) & {V.D1_CUE, V.T1_CUE}


def test_11_matched_information():
    w = V.sample_world(4); bank = W.make_bank(w, 4, 300, 1000, V.TRAIN)
    c, pp, st = W.world_ctx(bank, 4, False, 20, 8); c.pop("_pp64")
    tok, msk, _ = W.tok_arrays(st); assert np.array_equal(tok, c["tok"])              # tokens == the plug-in's statistics
    n64 = sum(v["n"] for k, v in V.bank_stats(V.subset(bank, np.arange(0))).items()) if False else None
    pr = c["tok64"][c["t64mask"] & (c["tok64"][:, 0] == 1)]
    assert np.expm1(pr[:, 28]).sum() <= W.NFRAG + 1e-3                              # stats64 built from <= 64 fragments


def test_12_unsupported_mechanisms():
    w = V.sample_world(5); bank = V.episodes(w, 400, [c for c in V.TRAIN if c[3] == 0 and c[2] == 0], 5)
    pp = V.plugin_params(V.bank_stats(bank))
    assert np.allclose(pp["r"][1, :, :2], .5) and pp["rho"][1] == pp["eps"][1]


def test_13_teacher_targets_detached():
    c = W.build_world("dev", 0, 0, False); d = W.to_dev(W.stack([c])); idx = torch.zeros(1, dtype=torch.long, device=DEV)
    lab = W.labels(d, idx); assert not any(v.requires_grad for v in lab.values())
    net = W.Net("controlled", "stats", "sct", 19, 23).to(DEV); loss = W.objective(net, W.batch(d, idx, "stats"), lab, "distill")
    loss.backward(); assert all(not v.requires_grad for v in lab.values())


def test_14_missing_evidence_masks():
    c = W.build_world("dev", 0, 0, False); d = W.to_dev(W.stack([c])); idx = torch.zeros(1, dtype=torch.long, device=DEV)
    net = W.Net("controlled", "stats", "deepsets", 19, 23).to(DEV); b = W.batch(d, idx, "stats"); lab = W.labels(d, idx)
    l0 = W.objective(net, b, lab, "labels")
    lab2 = dict(lab); lab2["X"] = torch.where(lab["V"] > 0, lab["X"], 1 - lab["X"])     # flip unverified X
    lab2["y"] = torch.where(lab["a"] < 2, lab["y"], 1 - lab["y"])                       # flip non-executed outcomes
    assert torch.allclose(l0, W.objective(net, b, lab2, "labels"))


def test_15_reproducible_generation():
    a, b = W.build_world("train", 3, 2, True, 5, 4), W.build_world("train", 3, 2, True, 5, 4)
    assert all(np.array_equal(a[k], b[k]) for k in a if isinstance(a[k], np.ndarray))


def test_identification_helper_and_em():
    assert V.cue_identified(V.TRAIN_CUES) and not V.cue_identified([(0, 0), (1, 0), (2, 0), (0, 1)])
    w = V.sample_world(6); ws = 6
    bank = W.make_bank(w, ws, 300, 3000, V.TRAIN, (.1, .8)); st = V.bank_stats(bank); st2 = W.em_prior(bank, 300, st)
    q = V.episodes(w, 4000, V.TRAIN, ws, stream=9)
    err = lambda s_: ((V.plugin_predict(V.plugin_params(s_), q)[0][:, :2] - q["q"][:, :2]) ** 2).mean()
    assert err(st2) < err(st) / 2                                                     # correctly specified EM fixes MNAR


def test_c14_nested_phase2_prefixes_and_spearman():
    w = V.sample_world(300000); p = V.episodes(w, 2000, V.TRAIN, 300000, "strict", (.5, .5), 6)
    small = V.subset(p, np.arange(100)); big = V.subset(p, np.arange(500))
    assert all(np.array_equal(small[k], big[k][:100]) for k in small)
    assert W.spearman(np.zeros(10), np.arange(10)) is None
    assert abs(W.spearman(np.r_[1, 1, 2, 3], np.r_[1, 1, 2, 3]) - 1) < 1e-9
