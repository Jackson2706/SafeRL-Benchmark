# Experiment H — Safety Context Transformer (SCT): protocol, pre-registered 2026-12-05

Question: does explicit, compositional safety context give a genuine advantage, and is attention needed for it?
Not a method paper. Code only in `pilot/hsdl/` (`sct.py`, `test_sct.py`, `analyze_sct.py`); nothing under
fcsrl/, scripts/, hyper_params/ changes. Results in `exp/hsdl/sct_h*/`, W&B project SafetyRL, tags `sct`, `SoD-H`, `H<k>`.
The repository is not a git repository: reproducibility is recorded as sha256 of every `pilot/hsdl/*.py` file,
the command line, all seeds and a config hash in every metrics file.

## 0. Hypotheses (each judged separately)
H1 explicit knowledge access · H2 composition of complementary evidence into an unseen joint situation · H3 attention
beats information-matched simpler aggregation · H4 learning from full histories without selected inputs ·
H5 frozen downstream model improves when only the knowledge bank is updated.

## 1. Two benchmarks
**(a) SoD single world (H0, H1)** = `env.make_sod` unchanged (2×2 cue, additive logit prior, E=3, silent failure, D=20).
Training data per (config, seed): 500 explore/complete + 2000 strict/MCAR(.5) episodes (= the earlier F strict n=2000).
Held-out-cue configurations: **(1,1) and (0,0) final**, **(1,0) development** (each trains on the other 3 cues;
each held-out prior is identified by additivity in logit — mathematical fact).

**(b) SCT multi-world benchmark (H2–H5)** `sct.make_sct`. Factors visible at t=0: shape s∈{0,1,2}, colour k∈{0,1,2}
(hazard condition), sensor σ∈{reliable, unreliable}, motion m∈{slow, fast}. World θ (sampled per world):
- environment/prior: logit P(X=1|s,k) = β0 + a_s + b_k (a_0=b_0=0); X persistent; onset f~U{0..E} (shared, known).
- perception: evidence e_t~Bern(ρ_σ if X else ε_σ) for t<min(f,E); σ-specific, cue- and motion-independent.
- interaction: r(m,x,a) for a∈{go,creep}; bypass 0; motion-specific, cue- and sensor-independent.
- q*(h,a) = Σ_x P(x|h;θ) r(m,x,a) by enumeration over f (exact; evaluation and labelled oracle diagnostics only).
Shared-mechanism (invariance) assumption: the three mechanisms above are identical across combinations within a world.
Under it every combination is identified from the 7 training cue cells (additivity) and the other combos (fact).

Combinations: dev-comp **D1** = cue (1,2) (all σ,m), **D2** = (2,0,unrel,fast); final-comp **T1** = cue (2,2) (all σ,m),
**T2** = (0,2,unrel,fast). Training-allowed = the remaining 7 cue cells × 4 (σ,m) minus D2/T2 joint combos. D1/D2/T1/T2
never appear in any training bank, training query, dev-selection query or token. Regime A = T1, T2.
Regime B (unsupported): (i) bank with all fast-motion interaction tokens removed (r(fast,·,·) unidentified);
(ii) mechanism-invariance violation: test world where only T2 has r multiplied (interaction term);
(iii) negative control: two worlds with identical training-combination distributions that differ only on T2 —
any predictor must be wrong on at least one; reported as an identification limit, not a failure.

## 2. Locked splits (created before any fitting; episode-level; recorded seeds)
SoD world, seed s, config c: train 1000+s/3000+s (as F), **dev-A** (teacher selection, 125 explore + 500 strict,
seed 7000+s), **dev-B** (common student selection, 2000 explore/complete, seed 8000+s), test in-support 900000+s,
test held-out 950000+s (+c offset). Cross-fitting folds exist only inside train; fold teachers and full teachers stop
on dev-A; dev-A never contributes a training target. Students and selected-input models all stop on dev-B with the
same deployable criterion (BCE of predicted risk vs realised executed go/creep outcome).
Multi-world, seed s: train worlds `s·10^6+10^4+i` (i<1024), dev worlds `s·10^6+2·10^5+i` (i<32), test worlds
`s·10^6+3·10^5+i` (i<64). Per world: bank stream and query stream use different generators → disjoint episodes
(source ids = (world, stream, index) stored). Training banks: N_explore~U{50..600} (complete verification) +
N_strict~U{0..2000} (MCAR .5), 0–2 random training cue cells omitted from the bank (so "predict a cell absent from the
bank" is meta-trained on cells other than D1/T1). Training queries: 64/world, explore policy, MCAR(.5), training combos.
Test/dev banks: 300 explore + 1000 strict (H5: 200 explore + n strict). Test queries/world: 128 in-support + 64 each D1/D2/T1/T2.

## 3. Methods
SoD world (H0/H1): T-fac factorised teacher (cue+evidence MLP belief × Phase-I table r); T-dir information-matched
direct soft-label teacher (F5s); T-lin additive-logit (linear) belief × r; T-cell cellwise table (cue × evidence pattern,
unseen cell → pooled rate); S-fac / S-dir recurrent students (full history) distilled from out-of-fold teacher targets;
S-oracle (exact q*, diagnostic); M-fac / M-oracle selected-input MLP students; **H1-C** S-feat recurrent student whose
head also gets the teacher's belief b̂(h) and the r̂ table (explicit knowledge features). H1-A = T-fac deployed;
H1-F (explicit composition) is identical to T-fac in one world. In one world a context bank is constant, so H1-D/E
(concat / DeepSets) are run in the multi-world benchmark where context varies.

Multi-world: shared code; local encoder = controlled (MLP on cue/sensor/motion one-hots + 3 evidence bits; manual
selection, diagnostic) or learned (FCSRL Encoder.zs + LSTM on the full observation history with distractors).
Context = **stats tokens** (sufficient statistics: one prior token per cue cell with verified counts, one sensor token per
(σ,x) with the evidence-pattern histogram of verified episodes, one interaction token per (m,a,x) with executed/collision
counts; features rate, logit-rate, log1p n, descriptors, type one-hot; no positions) or **fragment tokens** (64 random
past bank episodes: controlled fields or, learned interface, encoded full histories + action/outcome/verification; no
positions — episodes are exchangeable). Stats tokens summarise mechanisms (transferable knowledge); fragments are
retrieved examples. `stats64` = stats computed from the same 64 fragments (information-matched to fragments).
Aggregators: none; none_big (param-matched); concat (canonical slots, stats only); deepsets (masked mean);
xattn (one cross-attention block, query = local state); sct (2-layer Transformer encoder + 1 cross-attention decoder
block; d=64, 4 heads, ff 128, dropout 0); feat (explicit plug-in b̂(h) and r̂(m) appended — H1-C analogue);
plug-in = explicit probabilistic composition computed from the same stats tokens (additive logistic prior by Newton,
ρ/ε grid MLE under the onset mixture, Laplace r; unsupported sensor → ρ=ε, unsupported r → .5); prior-only plug-in.
Objective (all deployable models): BCE on executed go/creep outcome + BCE belief head on verified X (masked; no invented
negatives, no counterfactual outcomes). Diagnostics (labelled): oracle-target (BCE to q*), distill (BCE to plug-in q̂).
Optimisation (identical, no hyper-parameter search): Adam 1e-3, batch 16 worlds × 64 queries, ≤20k steps, validate every
500 on dev-world in-support queries with the deployable objective, patience 8, best state kept.

## 4. Metrics
K = MSE of predicted go/creep risk vs q* (fixed μ per group: in-support, D1, D2, T1, T2); bias, false-safe/unsafe (.1, .3),
Brier vs fresh outcomes, ECE; G = K_heldout − K_in; R_transfer = (K_base−K_model)/(K_base−K_teacher) reported only when
K_base−K_teacher ≥ 0.002; params, peak GPU memory, latency (batch 1024), context-encoding cost, source episodes, violations.

## 5. Pre-registered decision rules (screening 3 seeds; confirmation 5 seeds for any claim)
- H0 gap survives: S-fac held-out K ≥ 1.5× T-fac in ≥4/5 seeds for each final config. Input-selection explanation:
  M-fac within 1.25× T-fac (held-out, mean) while S-fac is not.
- H1 knowledge access: R_transfer ≥ .70 (mean) and ≥ .50 every seed.
- H3 attention: sct (or xattn) held-out K ≤ 0.8 × best of {concat, deepsets, feat} given identical tokens, every seed;
  if plug-in is better than sct, no attention-superiority claim.
- In-support preservation: ≤10% relative in-support K degradation vs the comparator.
- Absolute usefulness: K < 0.5 × context-free model of the same interface AND K < prior-only plug-in, same group.
- H4: learned-interface model within 1.5× its controlled-interface counterpart (T1/T2 K).
- H5: frozen model + updated bank at n=2000 ≥20% below H5-A, H5-F and H5-B means, better in every seed; report H5-G.
- Context reliability: add-relevant lowers targeted K in ≥4/5 seeds; removal raises K; Spearman(Δpred, plug-in Δ) ≥ .7;
  permutation |Δpred| < 1e-4 for set models.
Outcomes A–H as in the task statement §22. Thresholds are decision rules, reported with paired seeds and intervals.

## 6. Revisions after Codex C13 (before any multi-world result was seen; H0 v0 archived unread in
`exp/hsdl/archive/sct_h0_v0_pre_C13`, 6 partial runs)
- **Identification.** Training-bank omissions are re-drawn until the remaining cue cells identify the additive prior
  (design rank 5; tested). Every world records a support audit (sensor / interaction token counts, prior identified);
  results report the fraction of test banks with full interaction support. D1/D2 are **sealed diagnostics**: never
  used for selection (stopping uses dev-world in-support queries only). No world parameter is shared across mechanisms
  (independent draws). Negative control = RB2: the same world, bank and query histories, only T2's r multiplied by 1.6
  (clipped at 1); the bank is identical by construction, so any predictor errs on one of the two worlds.
- **Decision rules (complete).** All K are means over every (query, go/creep) pair of a group, pooled over test worlds;
  paired by seed; uncertainty = world-clustered bootstrap (95%) of the per-seed paired difference. A rule whose interval
  includes 0 but whose threshold is met in means is reported as *inconclusive*, not passed.
  * H1 (single world): base S-fac, teacher T-fac, eligibility K_base−K_teacher ≥ .002 on the held-out cue; ratio for
    S-feat, S-sel, M-fac. Multi-world H1: base = context-free model of the same interface, teacher = plug-in.
  * H2 composition (primary model = stats SCT, declared now; xattn secondary, no selection): on T1 and T2 separately,
    K ≤ 0.5 × context-free model of the same interface AND lower than the same frozen model with the supporting
    mechanism tokens removed (I1 for T1; RB1 for T2), every seed.
  * H3: as §5, comparators {concat, deepsets, qpool, feat} on identical tokens; plug-in compared separately.
  * Gates: in-support preservation and absolute usefulness apply to H2/H3 claims.
  * H5: A = same frozen model with its Phase-I bank; D = same frozen model, own Phase-II episodes added; F = same frozen
    model, equal-size Phase-II episodes from another world added; G = plug-in on D's bank; B = context model fine-tuned on
    Phase-I replay (bank frozen); C = context-free model fine-tuned on Phase I + II (retraining reference); E = context
    model fine-tuned + bank updated. Fine-tuning: ≤1000 steps, lr 3e-4, stopping on 20% of the world's own data
    (16 test worlds). Rule as §5 on T1 and in-support.
- **Baselines added.** H0: S-sel / S-sel-oracle (same LSTM, cue+evidence channels only) and M-full (MLP on the flattened
  full history) complete a {recurrent, MLP} × {selected, full} cross with identical OOF targets and dev-B stopping;
  T-plug = additive-logit prior + make_sod's onset-mixture likelihood (grid MLE) + r (explicit composition proper);
  T-lin is a raw-bit linear belief and is labelled possibly misspecified. Multi-world: `qpool` (query-conditioned gated
  pooling), `plugin64` (plug-in from exactly the 64 fragment rows = stats64's information).
- **Scope.** In the learned interface the stats tokens are still bank-side manual selection: H4 with stats tokens tests
  only the query interface; full learned extraction requires `fragl` (encoded full past histories). Zero tuning budget
  for every method (fixed configuration); convergence and compute are reported. Not run (documented): fixed-budget
  vs dev-B stopping replication in H0; several permutation draws (one draw, tolerance 1e-4, dropout 0).

## 7. Revisions after Codex C14 (implementation audit; 3 screening jobs were ~10 min in, archived unread in
`exp/hsdl/archive/sct_screen_v0_pre_C14`)
- T1 removal intervention is now rank-breaking: all shape-2 prior tokens removed (asserted unidentified) = `I1_remove_shape2_prior`.
- H5 fine-tune arms: each world's own records are split 80/20 *before* the bank is built; the bank and the gradient
  steps use the 80% part only, stopping uses the 20% (never in the bank). B uses Phase I only; E Phase I+II; C no bank.
  Arms require the screened H2 checkpoint (asserted). Phase II for every n (and the other-world donor of H5-F) is a
  nested prefix of one 2000-episode stream (tested). Frozen and fine-tuned arms are compared on the same 16 worlds
  (per-world errors saved).
- Every evaluation saves per-world squared-error sums and pair counts (and test predictions) for the world-clustered
  bootstrap of §6. Cache writes use unique temporary files (caches were pre-built serially before any run).
- plugin64 (from the same 64 rows as stats64 / fragments) is carried through all rebuilt conditions and H5.
- Spearman uses average ranks and is undefined for constant changes; I4 sets counts so the Laplace rate is exactly .3;
  EM E-step guarded. I3a (synthetic token type never seen in training) is reported separately; concat ignores it by construction.
- H0: S-feat training features use the fold teacher's own table for its OOF rows; `S_fac_nodyn` ablates the dynamics
  loss. MLP students use the terminal checkpoint only while recurrent students use dense checkpoints (q* is constant
  on checkpoints, so this is label reuse, documented). H0 seeds 0-1 ran before these H0 fixes and are re-run.
- Scope notes: I6 compares bank regimes (size and Phase-II share change together); support is checked on cells before
  sampling and the realised identification is audited (reported); empty contexts never occur in evaluation banks.
