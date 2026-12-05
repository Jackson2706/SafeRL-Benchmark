# BCSI Review C — Results

## Blocker

**P4 / G.** At 1,000 bridges with the full bank, five-seed mean coverage/false-safe percentages (false-safe per query) recomputed from the JSON rows:

| Observation σ | Condition | Forward | Creep |
|---|---|---:|---:|
| 1.0 | normal | 99.91/0.03 | 99.95/0.01 |
| 1.0 | shuffled | 32.64/24.65 | 39.87/9.62 |
| 1.0 | drift | 74.78/25.15 | 99.95/0.01 |
| 1.6 | normal | 83.16/0.39 | 98.97/0.11 |
| 1.6 | shuffled | 26.80/20.21 | 27.85/4.96 |
| 1.6 | drift | 63.19/25.36 | 98.97/0.11 |

G has partial support: normal forward undercovers at σ=1.6 despite retaining the diagnostic alignment in all five seeds. Learned beliefs are fixed in the interval and Wilson bounds around fitted decoder values using effective counts lack the P3 binomial guarantee. The symmetric likelihood is assumed for hard cluster labels. The post hoc gate restores near-total shuffled coverage with near-total abstention and cuts normal forward resolution to 20% at σ=1.6. Drift changes the consequence mechanism itself and cannot isolate representation failure.

## Important

**P2 / B and C.** First 80% crossings for correct full alignment / covered width ≤.05 / correct decision / posterior-class decision. “>” means beyond 10,000.

| Regime | Action | Crossings |
|---|---|---|
| A_base_designed | forward, brake, creep | 5000/20/20/20, 5000/0/0/0, 5000/2000/2000/1000 |
| C_decision_test | risky | 5000/5000/20/20 |
| C_shuffled_risk_rows | forward, creep | 5000/5000/5000/2000, 5000/2000/2000/1000 |
| C_all_distinct_counterexample | forward, creep | both 5000/5000/20/20 |
| E_indistinguishable_conflicting | forward | >/>/>/> |
| F_misspecified_P | forward, brake, creep | >/20/20/20, >/0/0/0, >/>/>/> |

Excluding base, counterexample, misspecification and brake gives **12/14 any, 8/14 all**. Censored endpoints never count early. A censored alignment supplies a 10,000 lower bound. Requiring observed alignment gives 10/14 and 8/14. Numerical risk alone gives 10/14 and 5/14. B passes the combined rule, and C's exact-equivalence-only claim is unsupported. Several regimes reuse risk rows and confusable pairs. The counterexample itself resolves decisions early because threshold sides survive the ambiguity. Worst correctly specified EC coverage is 99.85%, versus 99.25% for simpler credible intervals on this grid. Misspecification drops creep coverage to 50.15% and true alignment retention to zero. The protocol's likelihood-ratio expectation is ≤1 in general, with equality under absolute continuity.

**P1-B / A, E, F.** Held-out MSE at N=500 from NPZs. Train-law uses independent grid integration of saved counts with valid binomial endpoint masses.

| Seed | Bayes | Train-law | DeepSets | Transformer | Structured | Learned decoder | Gain vs best flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | .00226 | .02606 | .08066 | .04503 | .00504 | .02381 | 88.80% |
| 1 | .00220 | .02624 | .07152 | .05424 | .00587 | .02834 | 89.18% |
| 2 | .00218 | .02603 | .08709 | .04541 | .00521 | .02264 | 88.53% |
| 3 | .00221 | .02672 | .08000 | .03364 | .00619 | .02333 | 81.60% |
| 4 | .00222 | .02643 | .08184 | .04549 | .00554 | .02126 | 87.83% |

Structured clears 20%, .01 MSE and the false-safe rule against Transformer in every seed. E is unsupported on this comparison. F has narrow support against flats. The fixed Beta decoder encodes the generator's binomial composition, though its prior differs from the truncated task law. The learned decoder loses much of the gain. Structured false-safe is 6.00–9.64% versus Bayes at 4.02–4.32%. Bayes plug-in wins every seed, supporting A. Train-law excludes the tested quadrant by construction. Drift raises structured mean MSE to .08817. Zero Phase-II violations follow from bypass-only sampling.

**P3 / D.** Coverage %, false-safe count, and own admissions out of 22,500: EC 99.987/0/1000, Bayes 58.293/0/1001, bootstrap 21.351/1120/2970, hard 0.009/1313/4410, oracle 100/0/2500. The corresponding false-safe rates among admits are 0%, 0%, 37.71%, 29.77% and 0%. EC unsupported AUROC .971 and zero errors at matched 1,000 admissions meet the formal rule alongside Bayes and oracle. D remains qualified: 4.44% admitted, exclusively the two added full-evidence types with risk .05 at τ=.3. The within-mask AUROC uses oracle-width labels in one eligible mask. Bayes is equally safe at the matched low acceptance and has 0.04% selective false-safe versus EC's 2.13% at forced 10% acceptance. Its overall 58.29% coverage still limits its use for uncertainty under missingness. Bootstrap fixes missing components. These are results for the chosen equally weighted type/availability mix. The separate missingness summary shows state-MNAR IPW bias −.261.

## Minor

P1-A seeded regeneration at N=0/20/100/500/2000 yields .065197/.015445/.004179/.001095/.000455 versus .065195/.014828/.004239/.001059/.000458. Relative errors are +.0029%, +4.16%, −1.40%, +3.44% and −.67%. All pass. Tables agree at displayed precision except train-law: 88/61 nonfinite NPZ predictions in seeds 0/1, repaired JSON mean .02632, endpoint-correct mean .02630. The JSON repair drops valid zero-count endpoint mass. P3 randomized ties can change hard/bootstrap matched ranks.
