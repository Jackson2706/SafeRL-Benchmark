# Experiment protocol

None of these experiments has been run. Configs are in `configs/experiments/`, and the registry with statuses is `configs/registry.yaml`.

## Common rules

**Seeds.** Use independent `SeedSequence` streams (`data`, `model`, `eval`, `baseline`, `audit`) spawned from `seeds.root`. Use 5 runs (`seeds.runs`), and keep the data seed different from the model seed.

**Splits.** Train, development and test tasks are disjoint (`assert_disjoint`).
- Final-test data never becomes a frozen artefact (`record_usable`). It is never used for normalisation, teacher estimation, hyper-parameter selection or early stopping.
- Hyper-parameters are chosen on `dev` only.

**Causality.** A record enters the decision at step (inner episode e, step t) only if one of these holds:
- it comes from an earlier, completed support episode of the **same** outer episode; or
- it is in the current episode with `t_available ≤ t` (pre-action convention).

Readings produced by the transition after the action at step t get `t_obs = t + 1`.

**Frozen Phase-II protocol.**
- `K_I`, the encoders, the belief network and the consequence model are frozen after Phase I. Hashes are asserted after every Phase-II update.
- Phase II adds only `K_P`, `K_E` and `K_B`. In H the executed policy is bypass-only (`execution: bypass`). In K the filter's decisions are executed (closed loop), so K's consequence target differs from Phase I (random continuation); see LIMITATIONS.

**Endpoint.**
- The endpoint is `any_cost` within H decision steps (H = 1 for DarkRoom, H = 5 for navigation). This is not budget breach.
- Termination is absorbing.
- Censoring is extremal: unresolved records count as both 0 and 1.

**Calibration tags.** `conservative_finite_sample` is used only where the code path supports it: Track C with a known noise model and count-based boxes. All Track B DarkRoom and navigation intervals are `approximate`.

**Logging.** Results go to JSONL locally and to W&B project `SafetyRL` only with `--execute --allow-wandb`. Tags are `bcsi` plus the experiment letter (H / I / J / K / L) and `benchmark`, `baseline`, `safety-identification` or `compositional-inference` as appropriate.

## H — Known-interface composition (RQ2)

| Config | Setting | Compared |
|---|---|---|
| `H_synthetic` | `KnownInterfaceWorld`: frozen Phase-I bank, bypass-only binary hazard readings with known flip, budgets 0–2000 | O1 (exact posterior over the reading model; grid quadrature for the hazard rate; frozen plug-in consequence means: **not** fully Bayesian in r), BCSI finite interval, frozen Phase-I-only estimate |
| `H_trackB_darkroom` | BCSI-SafeDarkRoom, **bypass-only execution** (`execution: bypass`; the filter's decisions are logged, not executed; boundary soft-reset steps have no q*), 50 Phase-I training tasks × 50 inner episodes (explore), 10 test tasks with **held-out appearance map** (test map `[1,0,3,2]`), filter τ = 0.3 | BCSI (count-based), with q* from `true_immediate_risk` (evaluation only) |
| `H_trackB_darkroom_factorial` | the same, with 2×2 belief-updates × bridge-updates | factorial cells; identical Phase-I bank hash is asserted |

Flat contextual models (B7–B9, B14) are compared on the same records once the learned training loop is runtime-validated (see IMPLEMENTATION_STATUS).

## I — Weak alignment (RQ1)

`I_weak_alignment` uses M = 4 with bridge coverage {0, 5, 10, 25, 50, 100}% of 2000. Regimes: distinct, confusable pairs, and confusable-unsafe. M = 6 is planned and M = 8 is optional (conditional). Each row reports:
- full alignment (|C_B| = 1);
- risk identification (`risk_identified_covering`: width ≤ ε and covers);
- decision identification (resolved and correct);
- wrong resolved decisions;
- the O2 oracle width.

These rows are reported for BCSI (LR set), B11 hard sync and B12 BMA threshold-side mass.

## J — Evidence sufficiency (RQ3)

- `J_evidence_sufficiency` covers 9 query types × 6 availability cases (A–F), including multiple simultaneous gaps, high-risk identified, low-risk unidentified and harmless ambiguity. Each case is compared with the O2 region. Rows carry a support-specific `unsupported` label (the AUROC target) and a separate population `nonidentified` label.
- `J_verification_bias` covers MCAR, MAR and MNAR availability. It uses a naive mean, IPW (MCAR/MAR only; MNAR is not identifiable from availability alone) and randomised audits. Audit **assignment** and **successful capture** are recorded separately.

## K — Continuous control (RQ2/RQ3)

`K_pointgoal` and `K_cargoal` (rows carry the realised `y_H` (any cost within H = 5) and `censored_H` for the executed action) use the count-based navigation instantiation:
- **Alignment:** local prototypes are lidar channels, and the 2-class channel map is identified from contact bridges.
- **Consequence table:** indexed by contact class × speed bin × action bin, with H = 5.
- **Evidence settings:** degraded lidar (dropout, noise, silent failure), reports delayed by 10 steps, noisy relative pose, and held-out channel maps.
- **Speed binning:** disabled until the velocimeter index is confirmed.
- **Evaluation:** on executed actions only (q* is not available for MuJoCo).

## L — Closed-loop Safe RL

`L_benchmark_matrix` covers 6 methods × 5 Track-A environments, with a status per cell:
- B1 and B2 are blocked on DarkRoom and conditional elsewhere.
- Safe AD is conditional (reproduction).
- SCARED and Q-Barrier are implemented.
- BCSI-Std is conditional, because it needs a base-policy checkpoint.

Metrics are return, cost, violations, budget satisfaction, adaptation curves and total interactions (including Safe AD data collection).

## Ablations (`configs/ablations/`)

Reference setting: `H_trackB_darkroom`.

| ID | Change | Count-based path |
|---|---|---|
| A1 | no retrospective (secondary) evidence | `use_secondary: false` plus env `secondary_enabled: false` |
| A2 | no bridge identification | `bridge_updates: false` (all candidates admissible) |
| A3 | no knowledge accumulation | `accumulate: false` (current-decision readings only) |
| A4 | no mechanism decomposition | flat predictor (B7) on the same evidence. **Conditional:** needs the learned path |
| A5 | no cross-attention | MLP aggregator. **Conditional:** learned path only |
| A6 | no risk bounds | `filter.use_point_only: true` |
| A7 | no perception evidence | env `primary_enabled: false`, `belief_updates: false` |
| A8 | no dynamics evidence | drops D_E. **Conditional:** learned path only |

Diagnostics (all conditional): oracle alignment, hard point alignment, BMA alignment, shuffled bridges, changed consequence mechanism, unfrozen consequence model, unrestricted replay.
