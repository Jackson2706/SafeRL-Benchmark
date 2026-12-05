# BCSI pilot protocol — pre-registered 2026-12-05

Bridge-Grounded Compositional Safety Inference: a proof-of-concept for a supervisor meeting, not a method paper.
Code: `pilot/bcsi/` (new). Results: `exp/bcsi/pilot/` (new). Nothing in fcsrl/, scripts/, hyper_params/ or earlier
experiments is touched. Experiment H was stopped by the user (screening + H0 complete, C15/findings not written) and
is not restarted. Reused facts from earlier work: SoD-F/G and H already freeze the interaction bank in Phase II
(strict Phase II has no outcomes; F6-freeze / H5 use only Phase-I interaction tokens); H showed that an explicit
plug-in composition beat every learned aggregator on held-out combinations and that full-history extraction failed.

## 0. Questions and outcomes
RQ1 safety-functional identification (P2); RQ2 collision-free revision with frozen consequences (P1); RQ3 evidence
sufficiency (P3); P4 only if P1–P3 justify it. Outcomes A–G as in the task statement §16.

## 1. Model and quantities (finite, known likelihoods unless stated)
q*(h,u,a) = P(Y^{a,πc}=1 | h,u); terminal action, H=1. Composition q_C = b_s(h)ᵀ C_s r_{u,a}, C_s a permutation
(local → anchored prototypes). Admissible set C_B = {σ : ℓ_max − ℓ(σ) ≤ log(K/δ)}, K = number of candidate
permutations (24 for M=4, 720 for M=6), δ=.05. Validity (to be checked by Codex): under the true π and independent
bridges with known emission matrix P, E_π[L(σ)/L(π)] = 1 for every σ (local index distribution is σ-free), so
Markov + union over K−1 alternatives gives P(π ∉ C_B) ≤ δ(K−1)/K ≤ δ. Interval [q_L, q_U] = min/max of q_σ over C_B
(and over every other admissible component in P3). Three identification notions: complete alignment (|C_B|=1),
numerical risk (q_U−q_L ≤ .05 and q* ∈ interval), decision at τ (admit q_U ≤ τ, reject q_L > τ, else abstain; resolved
correct iff the decision agrees with q* vs τ).

## 2. Experiments
**P1-A** exact reproduction of the analytical pilot (seed 20261205, 1001-point grid, 2000 reps, N ∈ {0,20,100,500,2000}
retrospective observations, appearance of each observation uniform over the two novel appearances; test distribution
uniform over appearances; target = appearance-level q*(c, forward); Phase-I r̂ by Beta(1,1) from 200 trials per X, frozen).
**P1-B** multi-task learned comparison: tasks sample hazard priors, sensor error ε ∈ [.05,.3] (known, given to all),
two novel appearance codes (random vectors, never seen before at test), consequences r(x). Context = per-appearance
sensor counts + per-condition Phase-I trial counts (raw-pair equivalent sufficient statistics, identical for all
methods) and ε. Methods: frozen context-free predictor; replay (Phase-I data only — the only outcome data that exist);
exact Bayes (grid); flat DeepSets; flat Transformer; structured (learned belief from context × frozen Beta consequence
decoder). Meta-training targets: realised outcomes of the query (deployable); locked train/dev/test task seeds;
parameters frozen at test, only the context grows with N. Screening 3 seeds, decisive comparisons 5 seeds.
**P2-A** exact reproduction (4 prototypes, given P and R, N ∈ {0,20,100,500,2000,5000}, 2000 reps, query unit mass on
local 0, same bridges for all actions). **P2-B** robustness grid: within/between-pair noise, approximate equivalence,
all-distinct consequences (counterexample), M=6, two complementary bridge sources, non-uniform visitation, mixed query
belief, indistinguishable emission rows, decision test r=[.9,.7,.1,.2], τ=.5. Methods on identical bridges: oracle
alignment, ML hard alignment, Bayesian model averaging (uniform prior; 95% credible interval), model-free
synchronization (assignment maximising raw co-occurrence counts), evidence-constrained interval, safety-class
aggregation (posterior mass of the query's consequence class ≥ 1−δ).
**P3** finite environment with perception (belief), bridge (alignment) and interaction (consequence) components; cases
A–E by availability; 7 required query types; exact interval with unsupported consequences ∈ [0,1] optimised jointly
with alignment and belief; baselines: hard-alignment point, bootstrap percentile, Bayesian credible, evidence-
constrained, exact population oracle. Metrics: coverage, width, unsupported-query AUROC, false-safe decisions,
resolved fraction, selective risk–coverage (matched acceptance), width / oracle width.
**P4** minimal learned version only if P1–P3 hold (decided and recorded before running).

## 3. Pre-registered decision rules
- P1-A reproduces the reference table within 10% relative (N ≥ 20) and 1% at N=0.
- P1-B: a learned architecture "wins" only with ≥20% lower held-out MSE than the best information-matched learned
  baseline in every seed, no false-safe increase > .02, and it is compared separately to exact Bayes (Outcome A if
  Bayes is best).
- P2 Outcome B: in ≥ half of the meaningful P2-B regimes (excluding the deliberately exact-equivalence base case and
  the counterexample), risk or decision identification reaches 80% with ≤ 1/2 the bridges full alignment needs;
  Outcome C otherwise. Interval coverage of the true risk ≥ 1−δ required in every regime (else the set is invalid).
- P3 Outcome D: evidence-constrained intervals cover ≥ 95% of true risks, AUROC ≥ .9 for unsupported queries, and at
  matched acceptance their selective false-safe rate ≤ the best baseline's; trivial abstention is reported, not rewarded.

## 4. Revisions after Codex review A (before any P2-B/P3/P1-B result; only P1-A and the P2-A base regime had run)
- **Endpoints (locked).** Immediate violation after the terminal action (H=1, no continuation policy). Bridge grid
  NS = {0,20,50,100,200,500,1000,2000,5000,10000} (superset of the requested grid), 2000 reps, δ=.05, tolerance .05.
  Risk and decision identification are separate endpoints; an 80% crossing not reached by N=10000 is reported as
  censored (">10000"). Coverage failure rule: Wilson 95% upper bound of interval coverage below .95 in any regime
  (Bonferroni across regimes×N reported alongside).
- **Transport assumptions (stated, then stressed).** Consistency; Phase-I action positivity per anchored prototype;
  actions randomised in Phase I (exchangeability given prototype/condition); conditional intervention risk invariant
  across source, history and phase given anchored prototype (and u). Emission alignment provides no evidence about
  consequence invariance: P1 adds a consequence-drift stress (Phase-II world's r changes, identical sensor data) and
  P2/P3 inherit the assumption explicitly. RQ2 is restricted to the stipulated retrospective-sensor mechanism (known
  flip rate, observation independent of the policy); selective verification is out of scope here (SoD-G showed it can
  reverse gains).
- **Bridge likelihood.** Conditional on the observed local indices (design is permutation-free): ∏ P^{(s)}_{σ(i),j}.
  Known P is an oracle-calibration assumption; P2-B adds a misspecified-P stress (data from a different P than the
  likelihood uses). Ties kept (≤), all candidates retained at N=0, fixed candidate family (no pruning).
- **Structural vs finite-N ambiguity.** For each regime, the structural class = permutations inducing the same observed
  law (identical emission rows of every source under positive visitation); its size, risk diameter and decision
  invariance are reported separately from finite-N identification.
- **Regimes added:** shuffled risk rows (confusable pairs have different risks), indistinguishable rows with
  conflicting decisions, redundant vs complementary two-source designs, misspecified P.
- **Baselines.** Primary synchronization comparator = known-P ML; raw-count assignment kept as a labelled
  calibration-blind heuristic. Safety-class aggregation redefined: posterior mass of {σ: q_σ ≤ τ} (admit if ≥ 1−δ,
  reject if mass of q_σ > τ ≥ 1−δ, else abstain); continuous risk uses the 95% posterior credible interval.
- **P3 feasible set.** Simultaneous set with budget δ/3 each for belief (Bonferroni Wilson box on the local-prototype
  frequencies ∩ simplex), alignment (likelihood set at level δ/3) and supported consequences (Bonferroni Wilson per
  supported cell); unsupported consequences ∈ [0,1]. q_L/q_U are exact min/max of the linear composition over each
  admissible σ (greedy LP over box∩simplex), unsupported cells entering at 0 / 1 inside the same optimisation. The
  population oracle uses the same feasible model with infinite data (exact b, structural alignment class, exact
  supported r). Baselines share the support assumption (unsupported r prior Beta(1,1) / point .5). AUROC is reported
  overall and within strata with identical support masks (so it cannot be won by a support-mask lookup).
- **P1-B.** Exact Bayes uses the identical counts and the frozen decoder; controls: N=0 (no retrospective labels),
  shuffled sensor labels across appearances, consequence drift. Absolute usefulness: MSE ≤ .01 at N=500.

## 5. Revisions after Codex review B (implementation; P1-B and P3 rerun, old outputs in exp/bcsi/pilot/archive/)
- **P3:** no query type was identifiably low-risk, so the EC interval could never admit (Outcome D unevaluable).
  Added types 8 (identified low risk) and 9 (harmless pair ambiguity at low risk). Exact Clopper–Pearson intervals
  replace Wilson in the EC construction (finite-sample guarantee). Separate RNG streams for data and baselines. Selective
  evaluation: forced ranking by upper bound with random tie-break, at fixed fractions and at the EC's exact admission
  count, plus each method's own threshold admissions (n reported; undefined if zero). AUROC additionally within
  identical support/availability masks; width/oracle-width ratio where the oracle width is positive, absolute width
  where it is zero. The bootstrap is labelled a hard-estimator bootstrap (missing components fixed at defaults);
  a known-emission model bootstrap was not added (limitation).
- **P1-B:** "structured" now uses the prescribed fixed Beta(1,1) consequence decoder; the learned decoder is kept as
  the ablation `structured_learned_decoder`. "bayes" is an independent-uniform-prior plug-in (queried appearance only).
  Added `bayes_trainlaw`: exact posterior mean under the training task law (both appearances, consequences, and the
  held-out exclusion), optimal in-distribution and deliberately misspecified on the held-out combination. Replay is
  reported as a Phase-I-only fallback (identical to frozen); the pooled-action replay is a labelled negative control.
  Checkpoints and per-N inputs are saved.
- **P2 adjudication** (analyze.py): 80% crossings with censoring at 10000; Wilson upper bound of worst-N coverage,
  unadjusted and Bonferroni (z≈3.9); Outcome-B tally reported both as "any non-brake action early" and "all non-brake
  actions early". The misspecified-P regime is a stress test, reported separately; it is not part of the validity rule.
- **P4 (decided before its main runs, after seed-0 debugging):** IIC with the standard marginal-entropy weight λ=1.5 and
  5 restarts (plain IIC collapsed to 3 clusters). A goodness-of-fit gate on the alignment was added POST HOC after seed 0
  showed confidently wrong alignment under shuffled bridges; it is reported as a labelled variant beside the primary
  interval. Flat context Transformer / DeepSets are not run in P4: in a single world there is no task distribution to
  meta-learn from. The flat-vs-structured question is tested in P1-B; P4 compares against a two-stage contrastive
  alignment plus risk critic.
