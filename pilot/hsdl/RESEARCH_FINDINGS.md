# HSDL prototype — research findings (E0 + E1), 2026-12-04

**Bottom line.** In the controlled Delayed Hazard POMDP, the pre-registered test **falsifies** the
HSDL hypothesis at the registered effect size. Hindsight supervision of earlier recurrent states
helps a lot; *matched paired distinctions* (the HSDL-specific ingredient) add nothing beyond
ordinary individual hindsight prediction (B4), and randomly re-paired HSDL does as well as matched
HSDL. Recommendation: **revise** (drop pairing as the claimed mechanism; see §7).

## 1. What was built (and what is reused)
| Component | Status |
| --- | --- |
| B0 released FCSRL (TD3-Lag + FCSRL repr) | **Exact released code**, unmodified; sanity run only (2 short epochs, reduced budget via a copied config, exit 0): `exp/hsdl/b0_sanity/`. Not a reproduction of paper numbers. |
| Env: Delayed Hazard POMDP (`pilot/hsdl/env.py`) | New, numpy. Configs none/left/right; E=3 evidence steps, D silent-failure steps, decision left/right/stop. Exact Bayes history-conditioned risk q_t. Matched groups share distractors and (in hidden_near) the whole failure-period observation. |
| Encoder | **Reused** FCSRL `Encoder.zs` (MLP+AvgL1Norm) -> new LSTM(32). Dynamics consistency **reused** (`Encoder.zsa` + `cosine_sim_loss`, EMA target), adapted to recurrent latents, same for all arms. |
| B1 | *FCSRL-inspired recurrent Monte-Carlo* (realised discounted collision target, MSE) — **not** FCSRL's bootstrapped distributional feasibility. |
| B2/B3/B2-dense/B4/B4c/HSDL/HSDL-rp/HSDL+B4 | Simplified prototype baselines, same deployable net (16,705 params), same training-only decoder + context GRU (3,041 params, unused by B1/B2/B3/B2-dense), same data, 3000 steps, batch 128 groups, Adam 1e-3. |
| Eval | Frozen encoder; new linear and MLP(64) probes on train-split features (same budget for all); disjoint test split; plus each arm's own head. |

Tests: 15 pass (`pilot/hsdl/test_*.py`): exact posterior (independent Codex brute force + hand case +
Monte-Carlo calibration), pairing, hazard persistence, split disjointness, metric hand cases,
gradient paths (truncated decision loss cannot reach evidence; hindsight loss can), causality, reset.

## 2. Configuration (E1)
hidden_near (primary) and normal (control); D=20, E=3, p=0.2, rho=0.8, eps=0.1, 8 distractor dims,
H=32, full BPTT (primary) and truncated W=10 (ablation), seeds 0,1,2; 4000 train groups,
4000 test groups. lambda in {0.3,1,3,10} selected on held-out seed 99 (never reported) by linear
`mse_haz` → **every arm chose 10 (grid edge)**; locked at 10 for all. Commands: `bash pilot/hsdl/run_all.sh`
then `python -m pilot.hsdl.analyze exp/hsdl/e1 --out exp/hsdl/report` and `python -m pilot.hsdl.verdict exp/hsdl/report/per_seed_metrics.csv --W 0`.
All 109 runs are on W&B (jackson2706/SafetyRL, tags `hsdl`, `E1` / `lambda-select`).

## 3. Results (hidden_near, D=20, mean ± std over 3 seeds)
Primary: frozen **linear**-probe risk MSE on recoverable-hazard sides (`mse_haz`, lower is better).

| Arm | linear mse_haz (full BPTT) | MLP mse_haz | own head mse_haz | linear false-safe | linear mse_haz (W=10) | own head false-safe (W=10) |
| --- | --- | --- | --- | --- | --- | --- |
| B1 rec. FCSRL-MC | 0.0312 ± 0.0046 | 0.0248 | 0.0444 | 5.0% | 0.0742 | 10.9% |
| B2 distill | 0.0980 ± 0.0061 | 0.0223 | **0.0004** | 33.3% | 0.5343 | **90.1%** |
| B3 balanced | 0.1080 ± 0.0514 | 0.0195 | 0.0006 | 40.3% | 0.5336 | 89.5% |
| B2-dense (control) | 0.0088 ± 0.0038 | 0.0005 | 0.0005 | 2.0% | 0.0413 | 1.1% |
| B4 individual hindsight | **0.0044 ± 0.0011** | 0.0011 | 0.0008 | 1.4% | **0.0065** | 0.3% |
| B4c centred (control) | 0.0118 ± 0.0039 | 0.0023 | 0.0004 | 2.2% | 0.0238 | 0.5% |
| **HSDL** | 0.0136 ± 0.0087 | 0.0021 | 0.0007 | 1.6% | 0.0164 | 0.4% |
| HSDL random-pair (control) | 0.0107 ± 0.0084 | 0.0012 | 0.0004 | 1.6% | 0.0133 | 0.1% |
| HSDL+B4 | **0.0041 ± 0.0016** | 0.0006 | 0.0004 | 1.6% | 0.0074 | 1.0% |

Per-seed linear mse_haz (full BPTT), HSDL vs B4: 0.0221/0.0032, 0.0048/0.0045, 0.0138/0.0054.
Future-context removed (`ctx=zero`, full BPTT): B4 0.0039, HSDL 0.0067 — context is not the cause.
Normal perception (full BPTT): B2 0.0013, B4 0.0045, HSDL 0.0015 — the problem exists only under failure.
False-unsafe ≤ 0.65% for every arm (no over-conservatism). Efficiency: deployable params identical
(16,705); training time 38–56 s/run; inference ~1.5–2 ms per 23-step episode (batch 1, GPU).

**Pre-registered verdict** (`verdict.py`): **FALSIFIED** at W=0 and at W=10, also on the true-side cohort.
HSDL/B4 ratio = 3.1 (full) and 2.5 (W=10); HSDL wins 0/3 seeds against B4 and against HSDL-random-pair (full BPTT).

## 4. Interpretation
1. **Representation-induced false safety is real here only under truncated credit assignment.**
   With W=10, B2/B3's *own heads* call 90% of recoverable hazards safe (the decision loss cannot reach
   the evidence). With full BPTT, B2's own head is near-exact (0.0004): the LSTM *does* keep the
   evidence, but in a form that a fresh linear probe reads poorly (and degrades toward the decision step,
   see retention figure). So the full-BPTT gap is about *linear accessibility* of the memory, not loss of it.
2. **Earlier-checkpoint supervision is what matters.** B4, B2-dense, HSDL, HSDL-rp all fix both effects.
   B2-dense (no decoder, no context, just q_t at every step) is already strong — the gain is largely
   "dense supervision with a short gradient path".
3. **Matched pairing does not help.** HSDL < B4 in all seeds, and HSDL ≈ HSDL-random-pair. Consistent with
   C1's derivation: the paired loss discards conditional-mean error (common-mode), which removes
   useful signal rather than adding any.
4. **Balanced sampling (B3) does not help** (worse and higher-variance than B2).
5. **Downstream decision rule is uninformative** in this env: with one hazard, choosing the lower-risk
   side is almost always safe; conditional collision is 0.34% for every arm except W=10 B2/B3 (41%).

## 5. Codex reviews
C1 design (`reviews/C1_design_review.md`), C4 implementation (`reviews/C4_impl_review.md`); all
blockers fixed before E1 (full-BPTT primary, new controls, executable verdict, true-side cohorts).
C5 independent results verification: confirmed, see §8.

## 6. Limitations
- One synthetic task, 3 seeds, one D/p/H setting; E2–E5 (duration, rarity, capacity, generalisation) not run,
  so required figures 1, 2, 5 are not produced (no fabricated plots).
- lambda chose the grid edge (10) for every arm; larger lambda untested (equal for all arms).
- At equal lambda, HSDL's pairwise loss has a different effective scale than B4's individual loss;
  the lambda sweep covers a 33x range, which mostly but not formally controls for this.
- Hazard-class accuracy uses 2 sigmoid outputs, not a 3-class probe.
- Downstream task too easy to discriminate methods; no RL (Stage C with PPO-Lag) yet.
- B0 sanity only checks that the released code runs; FCSRL's SubprocVectorEnv identical-clone issue
  (reported earlier) still applies to released-script test curves.

## 7. Recommendation: **revise** (not continue as-is, not abandon the problem)
- Drop "matched paired distinction" as the claimed mechanism; it is not supported.
- The robust finding is: *recurrent safety representations trained only at the decision step lose
  (truncated BPTT) or bury (full BPTT) recoverable hazard evidence; dense/hindsight supervision of
  earlier states fixes it.* B4 / B2-dense are now the methods to beat — and they are not novel by themselves.
- Before further method work: (a) make the decision task discriminative (two hazards, or a cost-limited
  stop), (b) run E2 (D up to 100) and E4 (H=8) where retention is harder, (c) widen lambda,
  (d) only then test whether any new idea beats B4/B2-dense under full BPTT.

## 8. Codex C5 independent verification (`reviews/C5_results_review.md`)
- **Verdict stands: FALSIFIED** at W=0 and W=10; no blocker. All 207 per-seed rows and 69 aggregates
  recomputed from raw `metrics.json` match (max diff 1e-16); verdict re-derived by hand; figures match data.
- Independent re-fit of the linear probe from saved checkpoints (seed 0, full BPTT): HSDL 0.0218–0.0231
  (saved 0.0221), B4 0.0031–0.0033 (saved 0.0032).
- Caveats raised (important):
  1. lambda at grid ceiling for all arms; HSDL improved 3→10 and may keep improving. Equal lambda does not
     equalise gradients (paired loss: 4x on the antisymmetric component, 0 on the shared one); a measured
     snapshot showed similar auxiliary gradient norms (HSDL 3.5e-4 vs B4 3.7e-4). A gradient-matched or wider
     sweep could change the ranking.
  2. **Readout dependence:** on each arm's *own head*, HSDL is slightly better than B4 (0.00069 vs 0.00085
     full; 0.00150 vs 0.00192 W=10), though all heads are near-exact. The negative result is about the
     pre-registered frozen linear-probe metric.
  3. On the held-out selection seed, HSDL beat B4 at W=0 (0.0175 vs 0.0193) — n=3 seeds leave the size of
     any incremental effect uncertain; random-pair beat matched HSDL on selection too.
  4. Decision rule is insensitive (HSDL and B4 equal the exact-risk oracle's conditional collision 0.34%).
