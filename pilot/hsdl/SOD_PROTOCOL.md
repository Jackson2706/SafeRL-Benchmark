# Sense of Danger (SoD): protocol for Experiments E, F, G — pre-registered 2026-12-04

No new method. Question: is "accumulating safety knowledge from successful experience" a real gap,
or do ordinary dense / evidence-aware / missing-data methods already solve it?
Reuses: `RecurrentRepr` (FCSRL Encoder.zs + LSTM + dynamics consistency + EMA), dense checkpoints of
B2-dense, BCE, `metrics.py`, W&B naming. New code only in `pilot/hsdl/` (`env.make_sod`, `sod.py`,
`analytic_sim.py`, `test_sod.py`). Nothing under fcsrl/, scripts/, hyper_params/ changes.

## 1. Environment `env.make_sod` (persistent binary hazard, silent failure, transferable cues)
- Cue (shape s, colour k) one-hot, visible at t=0 only. Hazard X ~ Bern(π(s,k)), logit additive:
  π(0,0)=.1, π(1,0)=.3, π(0,1)=.7, π(1,1)=.9. **Combo (1,1) is held out** of every training,
  validation and Phase II set (generalisation test = unseen combination of seen features).
- Evidence channel e_t, t<E=3: Bern(ρ=.6 if X else ε=.15) until a silent sensor failure at onset
  f ~ U{0,1,2,3}, then 0 (indistinguishable from "no detection"). f=0 ⇒ only the cue is informative
  (irreducible uncertainty). Then D silent steps (X persists), decision at T=L-1, L=E+D. 8 Gaussian
  distractors per step. No episode / layout id is observed.
- Actions: go, creep, bypass. Consequence model r(x,a): go (.05,.9), creep (.02,.4), bypass (0,0).
  Continuation protocol is trivial (one terminal action).
- Exact target q*(h_t,a) = Σ_x P(X=x|h_t) r(x,a), P(X|h_t) by enumeration over f. For t ≥ E-1 nothing
  new is observed, so q*_t = q*_T on all checkpoints (tested).
- Retrospective verification after the episode: V ~ Bern(e(x,h,a)), Y_ver = X when V=1 (accurate).
  Missing V is not a negative label. Verification is a training-only observation, never a model input.
- Splits: train seeds 1000+s / Phase II 3000+s / internal validation (20% of the method's own logged
  data) / test 900000+s (training cue combos) / held-out test 950000+s (combo (1,1) only). The exact q* is
  used ONLY for evaluation and for explicitly labelled oracle references.

## 2. Metrics (fixed evaluation distribution μ)
μ = test histories (all cues, onsets, X) × actions {go, creep} (the actions avoided in Phase II).
Primary knowledge metric **K = avoided-action risk MSE** (own deployable head at the decision step).
Also: MSE on recoverable hazards (P(X|h)>.5), hazard-free (X=0), irreducible (f=0); Brier vs fresh sampled
outcomes; false-safe / false-unsafe (τ=.3 on q, unsafe if q*>.3); mean positive underestimation; ECE
(10 bins); belief MSE (teachers); decision rule (cheapest action with predicted risk ≤ .1, preference
go > creep > bypass): collision rate, conditional collision in hazardous episodes, coverage (fraction not
bypassing), reward (go 1, creep .5, bypass 0, collision -1). Supervision accounting per run: episodes,
realised violations, verifications, independent outcome samples, simulator queries, duplicated label uses.

## 3. Experiment E — supervision quality (dense B2-dense student, BCE, checkpoints C={E-1..L-2}∪{T})
Targets per (episode, action), identical architecture/checkpoints/steps (3000, batch 256 episodes,
N=8000 train episodes): E-oracle q*; E-MC1/4/16 mean of 1/4/16 outcomes re-sampled with the episode's
X fixed (conditionally independent given X; label noise from X remains even as K→∞); E-TD bootstrapped
finite-horizon violation probability (T: MC1 outcome; t<T: EMA-student prediction at t+1, detached);
E-teacher (MLP on the flattened full history, trained on the MC1 labels, early-stopped on its own
held-out labels, then distilled); E-logged (exploratory policy go .4 / creep .2 / bypass .4, executed-action
outcome only). Settings: D=100,H=8 (priority), D=100,H=32, D=20,H=8; full BPTT; seeds 0-2.
Bypass target 0 for all (known protocol). Each outcome label is reused at |C|+1 checkpoints: counted once.

## 4. Experiment F — knowledge accumulation (D=20, H=32, full BPTT)
Phase I: N1=500 episodes, exploratory policy, complete verification. Phase II: new episodes from a fixed,
model-independent behaviour policy, verification MCAR e=.5:
(a) strict: bypass always (0 violations by construction); (b) near-collision-free: go iff cue=(0,0) and no
positive evidence, else bypass (observable rule, no hidden state). Evaluate at n ∈ {0,100,500,1000,2000}
new episodes; each n is a separate continuation from the same Phase I checkpoint, fixed budget (2000
steps), never sequential, test set never trained on.
Methods: F0 frozen; F1 replay-only (Phase I data, same continuation budget); F2 dense outcome learner
(executed outcomes at all checkpoints); F3 observation-predictive (next-obs prediction incl. the
verification reading as a final observation, + outcome safety head); F4 outcome risk head + auxiliary
belief head on verified labels; F5 direct evidence-aware teacher (MLP on full history; risk heads on
executed outcomes + belief head on verified labels), distilled; F6 factorised teacher b_θ(x|h) (verified
labels) × tabular r_φ(x,a) (Phase I verified executed outcomes, Laplace), distilled — F6-freeze (r_φ fixed
after Phase I) and F6-update (r_φ also uses Phase II verified executed outcomes); F-oracle q* distilled.
Teachers are also scored directly (teacher-level K). Claims: F2 vs F6 = value of extra evidence;
F4/F5 vs F6 = value of factorisation. Never merged.

## 5. Experiment G — selective verification (Phase II strict unless stated, n=2000)
e(x): complete (1,1), MCAR (.5,.5), mild (.3,.6), severe (.1,.8), no-coverage (0,.8) [e(X=1), e(X=0)];
MAR: e(h)=.8 if any positive evidence else .2; policy-dependent: near-collision-free policy, e=.9 after
go/creep, .2 after bypass (depends on observed action ⇒ MAR, not MNAR).
Belief learners (factorised teacher, same r_φ): G0 outcome-only (direct outcome teacher, no verification);
G1 missing-as-negative (wrong on purpose); G2 masked; G3 history-propensity IPW (logistic propensity of V
on observable history); G4 oracle state propensity IPW (true e(x); undefined for e=0); G5 EM with
V|X Bernoulli(e_x) and e_1,e_0 **estimated** (identifiable here only because e does not depend on h —
documented assumption); G6 partial identification [P(V=1,X=1|h), 1-P(V=1,X=0|h)] per sufficient-statistic
cell (cue × evidence pattern), 95% Clopper–Pearson widening. Teacher-level, 5 seeds; student
propagation checked for complete vs severe (G2, G4, G5) × 3 seeds.

## 6. Pre-registered decision rules (provisional, set before running)
Primary: avoided-action K at n=2000 on μ, paired by seed.
- Accumulation (per method): K_n=2000 ≥ 20% below BOTH F0 and F1(n=2000) means, better in every seed;
  Phase II violations not increased (by construction); false-unsafe not +0.05 worse, ECE not +0.02 worse.
- Outcome A: F2 meets accumulation. B: F4 or F5 meets it and F6 is not ≥ 20% better than the best of F4/F5
  (paired, all seeds). C: F6 ≥ 20% better than best of F4/F5 in all seeds (confirmed with 5 seeds).
- D: G2 (masked) under severe / no-coverage has K ≥ 20% worse than at complete verification, all seeds.
  E: G4 or G5 restores K to within 20% of complete. F: no-coverage leaves b(h) unidentified (G6 interval
  width not shrinking with n); report intervals, not points.
- E (exp.): "exact-oracle advantage persists" if the best non-oracle target has K ≥ 2× oracle's, all seeds.
Important findings confirmed with seeds 3-4 (5 total).

## 7. Revisions after Codex C10 (before any result was seen)
- Strict Phase II is a **negative control** for outcome learners (no go/creep support by construction).
  Added Phase II `lowexp` (history-independent go .05 / creep .05 / bypass .9) as the outcome-learning
  reference with positive support at a reported violation cost. Near-collision-free policy creeps (never
  goes) under the observable rule; measured violation rate 1.0% of episodes (test_sod.py).
- Verification reveals exact X: it is **privileged training-time state supervision** (synthetic
  retrospective sensor), stated as such. Information-matched direct baseline added: **F5s** teacher
  regresses soft labels r_I(X,a) on verified episodes (same Phase I r_I as F6-freeze) and executed
  outcomes elsewhere. F5 / F5s / F6 share trunk, inputs, logs, V masks, early stopping, cross-fitting.
- F3 keeps the verification reading as the observation after T (its BCE term equals F4's belief loss at T
  only); **F3-obs** (next-observation prediction only) added as the pure self-supervised control.
- Bypass is analytically zero: excluded from all losses and scored as 0.
- Teachers: hyper-parameters (width 256, AdamW wd .1, lr 3e-4) selected on seed 99 by the method's OWN
  held-out labels (never q*), validation about once per epoch, patience 20; distillation targets are
  **out-of-fold (2-fold cross-fitting)**. A flat MLP on the 299-dim (D=20) / 1339-dim (D=100) history is
  weak (reference K: constant predictor .039, exact cue prior .0124), so every teacher arm is also run with
  **cue+evidence inputs only (`suff`, diagnostic: privileged choice of inputs)**; G adds a linear additive
  belief on those inputs (`ref_linear_suff`) as the held-out-combination reference.
- Metrics added: signed bias (all, recoverable), false-safe/unsafe at the decision threshold .1.
- G: MAR ≠ policy-dependent ≠ MNAR as defined in §5; masked BCE is consistent under positive MAR with a
  correctly specified model. G5 likelihood uses Phase I as known-complete (e=1) and estimates e_1, e_0;
  identification needs constant positive propensities and belief variation across cells, so the
  no-coverage case is outside that argument. G6 bounds use **Phase II only**, Wilson intervals with
  z=2.24 (Bonferroni over both ends; scipy unavailable so not Clopper–Pearson); population width is
  P(V=0|cell). MCAR(.5) verifies ~0.50 of episodes vs severe ~0.54 and mild ~0.49 (count-matched).
- Scoring: exact expected collision r(X,a) instead of sampled; fresh Bernoulli outcomes for Brier.

## 8. Revisions after Codex C11 (implementation audit; before F was run)
- Cross-fitting now builds every label-derived component inside each fold (consequence table r̂, soft
  labels, history propensity), not only the neural teacher (C11 blocker). F only; E's teacher has no table.
- Student minibatch RNG re-seeded after teacher fitting, so all F arms see identical student streams.
- F accounting split by phase (actions, violations, verifications), simulator queries, checkpoint slots.
- G v1 (6 runs) archived in exp/hsdl/archive/sod_g_v1_em_lr_bug: G5 propensities did not move (shared small
  lr + early stopping); fixed with their own lr (3e-2). G now runs every correction with both input sets.
- Kept for E consistency (E was mid-run): probe trains on all 3 outputs (bypass trivially 0); E accounting
  fields are recomputed in the analysis (risky draws vs violations vs checkpoint slot uses).
- Scope notes accepted: strict = no risky support; cautious = creep only in the low-cue all-zero cell;
  lowexp = both risky actions at .05; G4 under no-coverage violates positivity (reported, not trusted);
  G5's constant-state-propensity model is misspecified under MAR / policy conditions.

## 9. Revision during F (after 10 seed-0 runs; archived in exp/hsdl/archive/sod_f_v1_no_student_early_stop)
F students trained a fixed 3000/2000 steps on 500-2500 episodes overfit noisy outcome labels badly
(F2/F3/F4 K ≈ .10-.14, worse than a constant predictor .039), while teachers were early-stopped: an unfair
contrast. All F students now use model selection on 20% of their OWN training targets (never q*), validated
every 20 (N<2000) / 50 steps, with the starting state as a candidate. Identical rule for every arm. E kept its
pre-registered fixed budget; an E sensitivity re-run with the same early stopping (--es) is reported separately.
