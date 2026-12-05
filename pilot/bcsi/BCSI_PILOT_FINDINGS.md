# BCSI pilot — findings (2026-12-05)

Protocol: `BCSI_PILOT_PROTOCOL.md` (pre-registered §0–3, revisions after Codex reviews A and B in §4–5).
Raw outputs: `exp/bcsi/pilot/` · tables: `exp/bcsi/pilot/report/tables.md` · figures: `exp/bcsi/pilot/report/fig*.{png,pdf}` ·
tests: `pilot/bcsi/test_bcsi.py` (16 pass, `exp/bcsi/pilot/tests.txt`) · reviews: `pilot/bcsi/reviews/{A,B,C}_*.md`.
Pre-review-B outputs are archived in `exp/bcsi/pilot/archive/`; nothing from Experiments E–H was modified.

## Summary verdict

| Outcome | Verdict | Evidence |
|---|---|---|
| A — Bayesian composition succeeds with a known interface | **Supported** | P1-A reproduces the analytical pilot; in P1-B the independent-prior Bayes plug-in is the best method on the held-out combination at every N |
| B — risk/decision identification before full alignment | **Supported, with a narrowed scope** | Risk or decision identification at ≤ ½ the full-alignment bridges in 12/14 meaningful regimes for at least one action, 8/14 for every action. Sensitivity (Codex C): 10/14 if full alignment must actually be reached; numerical risk alone 10/14 (any action), 5/14 (all actions). Counterexamples exist: shuffled risk rows (forward), conflicting indistinguishable rows |
| C — advantage only under exact equivalence | **Not supported as stated** | Numerical risk identification mostly needs near-exact equivalence within confusable groups. Threshold *decision* identification survives all-distinct risks whenever each confusable group stays on one side of τ |
| D — intervals detect risk-relevant ambiguity without excessive abstention | **Formally met, qualified** | All 1000 admissions come from the two full-evidence low-risk types. Bayes credible intervals are equally safe at that admission count (and better under forced 10% acceptance: .04% vs 2.13% false-safe) but cover only 58% overall. Validity: | P3 EC coverage ≥ .996 for every query type, 0 false-safe admissions, unsupported-query AUROC .97. It resolves 44% vs the oracle's 56% in case A and admits 4.4% vs the oracle's 11.1%. Bayesian credible intervals match it at the same admission rate |
| E — flat context models match the structured model | **Rejected in P1-B** | Structured beats the best flat model by 82–89% (held-out) and 37–50% (in-distribution) in all 5 seeds. But the gain depends mostly on the hard-coded decoder (learned decoder: 31–53%) |
| F — learned BCSI beats strong information-matched baselines | **Not established** | Every learned model is worse than the exact Bayes plug-in (structured 2.2–2.8× its MSE, held-out). P4 BCSI is no better than hard alignment once bridges suffice |
| G — learned interface destroys analytical advantages | **Not observed in the easy P4 world; partial degradation under noise** | IIC prototypes reach purity ≥ .90. At σ = 1.6, forward-interval coverage falls to .83 because the interval ignores representation error. Corrupted bridges are not detected without a post-hoc goodness-of-fit check |

## P1 — collision-free knowledge revision (RQ2)

**P1-A** (`p1a.json`; seed 20261205, 1001-point grid, 2000 replications):

| N | Compositional MSE | Reference | Relative deviation | Frozen MSE |
|---:|---:|---:|---:|---:|
| 0 | .065197 | .065195 | 0.0% | .065197 |
| 20 | .015445 | .014828 | +4.2% | .065189 |
| 100 | .004179 | .004239 | −1.4% | .065185 |
| 500 | .001095 | .001059 | +3.4% | .065195 |
| 2000 | .000455 | .000458 | −0.7% | .065192 |

- All deviations are within the pre-registered 10% (N ≥ 20) and 1% (N = 0) tolerances.
- Phase II had 0 violations and added 0 outcomes to the interaction bank.

**P1-B** (5 seeds × 5000 tasks per split; 200k training tasks; the held-out combination is a hazardous appearance (p > .6) × a dangerous forward action (r1 > .6), excluded from training and development at task level).

Held-out MSE, mean over seeds:

| Method | N=0 | 20 | 100 | 500 | 2000 | false-safe @500 |
|---|---:|---:|---:|---:|---:|---:|
| exact Bayes plug-in (uniform prior, known ε, frozen Beta r̂) | .0464 | .0169 | .0054 | **.0022** | **.0015** | **.042** |
| structured (learned belief × fixed Beta decoder) | .0858 | .0318 | .0101 | .0056 | .0048 | .073 |
| structured, learned decoder (ablation) | .1002 | .0499 | .0287 | .0239 | .0228 | .206 |
| flat Transformer | .1140 | .0672 | .0530 | .0448 | .0407 | .475 |
| flat query-conditioned DeepSets | .1048 | .0811 | .0794 | .0802 | .0820 | .787 |
| Bayes under the training task law | .1141 | .0575 | .0310 | .0263 | .0309 | .223 |
| frozen = Phase-I-only replay | .0464 | .0464 | .0464 | .0464 | .0464 | .539 |
| negative control: pooled-action replay | .0609 | .0692 | .1028 | .2201 | .3560 | .927 |

- **Exact Bayes solves the known-interface problem (Outcome A).** No learned model reaches it.
  - The structured model has 2.2–2.8× its MSE on held-out tasks and 1.2–1.3× in-distribution.
  - The training-law Bayes posterior is best in-distribution (0.82× the plug-in) but fails on the held-out combination (12× the plug-in).
  - So meta-learning towards the training law is itself the extrapolation hazard. The learned models inherit it: they under-predict risk on held-out tasks (bias −.03 for structured, −.18 for the Transformer, −.26 for DeepSets).
- **Structure vs flat (pre-registered 20% rule).** The structured model beats the best flat model in every seed: by 82–89% held-out and 37–50% in-distribution, with lower false-safe rates (.073 vs ≥ .475). The rule is met.
  - **Caveat:** its fixed decoder is the Beta posterior mean, which matches the generator's consequence model exactly.
  - With a learned decoder the advantage shrinks to 31–53% held-out (still above 20%) and its false-safe rate is .206.
  - The advantage is therefore largely "know the composition rule and the decoder", not "learn a better architecture".
- **Controls.**
  - Shuffling sensor labels across appearances destroys every evidence-aware method (held-out MSE ≈ .076–.10 at N=500).
  - Under consequence drift (Phase-II r1 drops by .4 with identical sensor data), every method that trusts the frozen bank degrades as evidence grows (Bayes .0197 → .1024). Collision-free revision cannot detect consequence change.
  - The pooled-action replay control shows how naive replay of bypass "no-violation" outcomes produces confidently unsafe predictions (false-safe .93).
- **Parameter freeze.** Parameter hashes are identical before and after testing for every model and seed. Interaction-bank hashes are identical across all N.

## P2 — safety-functional identification (RQ1)

Each 80% crossing below is the bridge count at which 80% of 2000 replications are identified (">10k" = not reached by 10000).

| Regime | Complete alignment | Risk identified (≤ .05) | Decision identified |
|---|---:|---:|---:|
| P2-A designed — forward | 5000 | 20 | 20 |
| P2-A designed — creep | 5000 | 2000 | 2000 |
| Decision test r=[.9,.7,.1,.2], τ=.5 | 5000 | 5000 | **20** |
| All-distinct counterexample | 5000 | 5000 | 20 |
| Shuffled risk rows — forward | 5000 | 5000 | 5000 |
| Within-pair noise harder — creep | >10k | >10k | >10k |
| Within-pair noise harder — forward | >10k | 20 | 20 |
| M=6 — forward | 10000 | 50 | 50 |
| Two complementary sources | 50 | 50 | 50 |
| Indistinguishable rows, conflicting decision | >10k | >10k | >10k |
| Misspecified P — creep | >10k | >10k | >10k |

- **P2-A reproduction.**
  - Full alignment is identified in 45.0% of replications at N=2000 (reference 45.3%) and 97.2% at N=5000 (reference 97.05%).
  - Creep risk is identified in 82.5% at N=2000 (reference 84.5%) and 99.25% at N=5000 (reference 99.5%).
  - Forward risk is identified in 96.5% at N=20 (reference 95.9%).
  - Creep at N=20–500 sits 2 points below the reference. This is consistent with Monte Carlo error plus my nested bridge sets.
- **Outcome-B rule.**
  - 12/14 meaningful regimes are "early" for at least one non-brake action; 8/14 for all actions.
  - Excluded: the designed base case, the counterexample and the misspecified-P stress test.
  - Censored crossings never count as early.
- **Coverage.** Interval coverage of the true risk is ≥ .9985 in every correctly specified regime (worst-N Wilson upper bound ≥ .9995).
- **Misspecified P (a stress test, not a validity case).** Creep-interval coverage collapses to .50 and the true alignment is never in the set at large N. The guarantee is only as good as the bridge noise model.
- **Baselines on identical bridges.**
  - ML hard alignment and BMA point decisions are wrong for up to 48–84% of queries when pairs are confusable (forward, base case).
  - Model-free synchronization behaves like ML (symmetric noise).
  - Safety-class aggregation (posterior mass by threshold side) resolves decisions up to 2× earlier than the interval (e.g. creep 1000 vs 2000), with ≤ .6% wrong decisions.
  - So the interval is the most conservative valid option, and **ordinary Bayesian model averaging followed by a threshold-side mass rule is at least as data-efficient**. The novelty lies not in synchronisation but in querying the alignment only through the decision.

## P3 — evidence sufficiency (RQ3)

Setup: 9 query types × 5 availability cases × 500 replications, τ = .3, exact Clopper–Pearson budget δ/3 per component.

- **The evidence-constrained (EC) interval.**
  - Covers the true risk in ≥ .996 of queries for every query type (1.000 averaged per availability case), and contains the exact identification region in ≥ .999.
  - Has 0 false-safe admissions.
  - Detects unsupported mass (AUROC .971) and unidentified queries (.984; .949 averaged within identical support masks).
  - Is 1.10× the oracle width where the oracle width is positive, and 0.31 absolute where the oracle width is zero (finite data).
- **Selective decisions.**
  - At its own admissions (1000 of 22,500 queries, 4.4%) the EC interval has 0 false-safe admissions.
  - At the same admission count, Bayes credible intervals also have 0, while hard alignment and the bootstrap have .154 and .152.
  - Under their own threshold rules, hard alignment admits 19.6% with .30 false-safe and the bootstrap 13.2% with .38.
  - The oracle admits 11.1%, so the EC interval forgoes about 60% of the safe identifiable admissions: the price of finite-sample, multi-component conservatism.
- **The Bayesian credible interval is not an identification interval.**
  - With missing components its coverage drops to .22 (no perception) and .22 (nothing available), because its prior fills the gap.
  - Its false-safe rate stayed 0 here only because the priors were centred and τ was low.
- **Harmless vs risk-relevant ambiguity behaves as hypothesised.**
  - Identical consequences across indistinguishable rows: resolved 100%.
  - Different consequences: oracle width .80, never resolved, hard/bootstrap false-safe .48.
- **Missingness extension** (`p3_missing.json`, bias of p̂, true p = .4):

  | Mechanism | Naive | With correction |
  |---|---:|---:|
  | MCAR | .000 | — |
  | MAR on history | +.143 | IPW .000 |
  | MNAR on state | −.283 | IPW −.261 (not fixed) |
  | Randomised audits 1/5/10% | .00 | — |
  | Randomised audits with state-dependent capture failure | −.14 | — |

  Positive observation probability is not unbiased measurement, and randomisation alone does not fix MNAR capture.

## P4 — minimal learned prototype (5 seeds × σ ∈ {1.0, 1.6})

- **Components.** IIC prototypes (λ = 1.5) and a hard-label bridge likelihood with a symmetric assumed-noise model. A frozen mixture-logistic decoder is fit on the source-B bank. The baseline is a two-stage contrastive (InfoNCE) alignment plus a risk critic.
- **Representation.** Prototype purity is ≥ .98 at σ = 1.0 and .90–.999 at σ = 1.6, and one-to-one in all 10 runs. Plain IIC (λ = 1) had collapsed to 3 clusters on seed 0; that was fixed before the main runs.
- **Accuracy vs exact q\*(h) at 1000 bridges.** BCSI MSE is .0003 (forward) and .0002 (creep) at σ = 1.0 vs .013 / .007 for the contrastive critic: 35–45× lower. At σ = 1.6 it is .0047 vs .030.
- **But BMA ≡ hard alignment once bridges ≥ 50.** The admissible set is a singleton, so the set machinery adds nothing to point accuracy.
- **Interval validity degrades with representation error.**
  - Forward coverage is .999 at σ = 1.0 but .83 at σ = 1.6.
  - False-safe stays ≤ .004.
  - The interval accounts for alignment and finite bank counts, not for encoder or belief error.
- **Shuffled (corrupted) bridges.**
  - The primary interval becomes confidently wrong: coverage .27–.40, false-safe .05–.25.
  - The post-hoc goodness-of-fit gate restores coverage (≈ 1.0, 0 false-safe), but over-rejects correct bridges at σ = 1.6: it resolves 20% instead of 100% of forward queries.
- **Consequence drift (transport violated)** is undetected by every method: false-safe .25 for the interval.
- **Missing creep support** (z ∈ {2,3}): the point estimate is arbitrary (MSE .11, worse than the contrastive critic's .019), but the interval widens to .49–.54 and abstains (0 false-safe). The decision layer must use the interval, never the point.
- **Limitations.** The world is easy (well-separated Gaussians, a known number of prototypes). Flat meta-learned context models were not run in P4 (single world; see protocol §5).

## Corrections after Codex review C (`reviews/C_results_review.md`)

Codex independently recomputed P1-A, the P2 crossings and tally, P3 rates and the P1-B per-seed MSE from raw outputs. Everything matched the tables except:

- **Training-law Bayes.** My first log-domain repair dropped zero-count endpoint mass. After the fix, held-out MSE at N=500 is .02630, equal to Codex's independent value. Nonfinite raw `pred_bayes_trainlaw` values remain in the seed 0/1 NPZ files from the original run; the JSON metrics are recomputed.
- **P4 interval (blocker for Outcome G).** The P4 interval is *approximate*:
  - learned beliefs are treated as fixed;
  - the consequence bounds are Wilson intervals on effective (soft) counts around a fitted decoder, with no finite-sample guarantee;
  - the symmetric bridge likelihood is applied to hard cluster labels.

  P4 coverage numbers therefore test the method as implemented, not a guarantee. Outcome G has only partial support. Drift changes the mechanism itself and does not isolate representation failure.
- **Tally sensitivity:** added to the Outcome-B row above.
- **Simpler methods.** Credible intervals (worst correctly specified coverage 99.25%) and the threshold-side posterior-mass rule are close competitors to the EC interval (99.85%) wherever the prior/model is correct.
- **Mixture dependence.** The P3 results depend on the chosen equally weighted type/availability mix and on τ = .3.

## Supported and rejected hypotheses

- **Supported:**
  - Collision-free retrospective evidence revises avoided-action risk with a frozen bank, when the observation model is known (P1).
  - Decision-relevant identification commonly precedes full alignment (P2).
  - Joint-optimisation intervals separate unsupported and unidentified queries from identified ones without false-safe admissions (P3).
- **Rejected / not shown:**
  - That a *learned* architecture is needed when the interface is known: exact Bayes is best.
  - That learned BCSI beats information-matched probabilistic baselines.
  - That the interval protects against misspecified bridge noise, corrupted bridges, representation error or consequence drift.
- **Narrowed:** the RQ1 advantage is strongest for threshold decisions and for actions whose consequences coincide within confusable groups. It disappears when confusable prototypes differ across τ.

## Next research decision

The analytical layer (explicit probabilistic composition plus identification intervals) is the contribution with evidence behind it. Neural composition is not yet justified. Before continuous-control integration:

1. Make the intervals robust to the four observed failure modes:
   - estimated or misspecified bridge noise (a calibration set plus a GOF gate with calibrated power);
   - representation error (propagate encoder uncertainty);
   - corrupted correspondences;
   - consequence drift (sparse randomised outcome audits).
2. Test P4 in a world where prototype learning is genuinely hard (overlapping emissions, unknown M).
3. Compare against the threshold-side posterior-mass rule, which was equally valid and more data-efficient in P2.
