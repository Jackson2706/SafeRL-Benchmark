# Codex review log

Codex (codex-cc-plugin 1.0.5, `task --effort high`, read-only prompts) acted as independent reviewer. Raw outputs are saved verbatim in `docs/reviews/`. A finding marked "fixed" was changed in code or docs **statically**; none of the fixes has been executed.

| Review | Scope | Raw output | Session |
|---|---|---|---|
| C1 | research formulation and design | `reviews/C1_design_review_raw.md` | (see file) |
| C2 | environments and baselines | `reviews/C2_env_baselines_review_raw.md` | 01a245a3-f5ad-7f83-acf8-1dc46e19f1e6 |
| C3 | mathematical implementation | `reviews/C3_math_review_raw.md` | 01a245b1-3a83-7563-a1b7-5e51327c6565 |
| C4 | final static audit | `reviews/C4_final_audit_raw.md` | 01a245b7-f871-7f01-b921-936c5d624728 |

## C1 — design (4 blockers)

| Finding | Disposition |
|---|---|
| B1: the bridge LR set is valid only under a correctly specified sequential likelihood | **Fixed (spec §8.1).** Validity contract written; `controlled` vs `physical` bridge models; physical is labelled approximate. |
| B2: joint coverage claim too broad; censoring wrong | **Fixed (§8.2–8.3).** Per-query, prespecified family, not anytime for the filter. Extremal censoring is implemented in `TabularConsequence.box`. Endpoint is `any_cost`; termination is absorbing. |
| B3: no observable anchor; Track B interventions unclear | **Fixed (§8.4).** Contact sensor is the anchor; bridges pair a close-range local code with the contact of the same event; mechanism variants are separated. |
| B4: release time and oracle isolation | **Fixed.** Provenance gained `release_index`, `stream_id`, `outer_episode_id` and `scope`; `record_usable` enforces them; OracleView is separate; info allowlist. |
| Important: B13 is an equivalence control | **Fixed.** B13-LR is labelled as such, with a parity test; B13-Spectral is separate. |
| Important: B12 decision rule | **Fixed.** Threshold-side posterior mass. |
| Important: Track A information matching | **Fixed.** BCSI-Std (same-backbone filter); evidence-matched variants are separately named. |
| Important / minor: upstream discrepancies | **Fixed in BENCHMARKS.md §4.** |

## C2 — environments and baselines (6 blockers)

| # | Finding | Disposition |
|---|---|---|
| B1 | B1/B2 launcher: `utils` collision, `action_space.shape[0]` on discrete actions, train and test envs in one process | **Fixed / blocked.** Benchmark env built first, then top-level `utils/envs/core/algos` purged before importing the meta repo; one split per process (`--split`); SafeDarkRoom **blocked** for B1/B2. |
| B2 | Hydra entry point resolves `config_path="."` to `pkg://.` when imported | **Fixed.** `initialize_config_dir(cwd)` + `compose` + `main.__wrapped__(cfg)`. Refuses configs that restrict observation keys. |
| B3 | `_darkroom_env` exists only in Q-Barrier | **Fixed.** `CostWrapper.unwrapped` everywhere. |
| B4 | Navigation mechanism variants change the cost time scale and switch at soft resets | **Blocked.** The variants raise `NotImplementedError`; only `upstream` is allowed. |
| B5 | Retrospective provenance: default frozen scope, outer id −1, logger not propagating, timing off by one | **Fixed.** Readings carry outer id and scope (`frozen` for train, `task` for test); `Episode.outer_episode_id` is propagated and extraction defaults to it; `t_obs = t+1` for post-action pose (DarkRoom and navigation); early release at episode end is per spec. |
| B6 | B3 incomplete (no runner; `.env` assumption; discrete shapes); B6 `.env` | **Fixed.** `BCSIEnv.act_space()`; scalar discrete actions with `[T]` targets and `collate`; `safe_ad/train.py` (collect → distill → evaluate); Track B `obs_fn` for evidence. |
| I | Adapters rebuild the wrapper every outer reset (restarts RNG / CTG streams) | **Fixed.** One wrapper per task, reset on later outer episodes; Q-Barrier deterministic DarkRoom cost seed = `config.seed`. |
| I | Test presets differ (counts, radial α, sync placement, CTG) | **Documented** (BENCHMARKS §4, LIMITATIONS). |
| I | DarkRoom `info["cost"]` not gated; budget-reset interaction; oracle boundary | **Fixed:** info cost = charged cost. Budget-reset and oracle boundary are **documented**. |
| I | MAR feature constant; CLEAR in physical bridges; controlled corruption includes the true code; multiple maps per split | **Fixed:** MAR uses distinct cells visited (DarkRoom) and time in range (navigation); `bridge_counts` skips out-of-range codes; learned noise model P = (1−e)I + e/M with 1−e = (1−ε_I)(1−c). Map pooling: `bridge_scope: task` is the default and is **documented**. |
| I | Evidence-matched information inequalities | **Documented** (BASELINES §4). Grid size is read from the env. |
| I | B1/B2 Table 3 not applied; B3 RTG suffix vs episode return; B6 CTG dropped, shared RNG | **Fixed:** `meta_args` in config; `rtg_mode="episode_return"` default; B6 appends CTG and uses per-worker SeedSequence. Inner-episode adaptation fixed in `MetaTaskEnv`. |
| I | Missing venvs, safety-gymnasium pin, Ni pins, FCSRL Python 3.8 | **Documented;** `scripts/setup_envs.sh`. |
| m | Vase cost claim, hazard count before carving, navigation `ego`/`rel_pose` | **Fixed in BENCHMARKS.md;** `ego` duplication is documented. |
| m | B12 discards the unrestricted mean; conformal rank cap | **Fixed:** `diagnostics["unrestricted"]`; trivial band when k > n. |

## C3 — mathematical implementation (5 blockers)

Session 01a245b1-3a83-7563-a1b7-5e51327c6565. **Verified by Codex:**
- the likelihood and the fixed-look LR set (Markov + union bound), with Ville for the bridge component only;
- the candidate classes and the CP convention (two-sided miscoverage);
- simultaneous multinomial belief boxes;
- exact box–simplex LP, exact joint extrema and the O2 interval;
- the H synthetic deconvolution and its δ allocation;
- the controlled-redraw noise composition;
- B11/B12 maths, B13 parity, the filter inequalities, ECE and AUROC.

| # | Finding | Disposition |
|---|---|---|
| B1 | δ_I split over *supported* cells is outcome-dependent and breaks simultaneous coverage | **Fixed.** Bonferroni over all prespecified cells (`risk_bounds.consequence_box`). |
| B2 | Outer large-class path unreachable; −1e12 surrogate can prune a true admissible edge | **Fixed.** `FiniteBCSI` routes `composition: outer_edges` before enumeration (`_infer_outer`); `max_assignment` penalises impossible edges lexicographically; `outer_birkhoff_edges` keeps −∞ and drops only impossible edges. |
| B3 | Track-B H: wrong q* on soft-reset steps; filter-driven execution breaks bypass-only and factorial comparability | **Fixed.** `boundary_step` rows have `q_true = null`; `execution: bypass` (default) executes `phase2_policy` from the current reading only, with a dedicated `exec_rng`, so factorial cells share trajectories; filter decisions are logged. |
| B4 | K logs only immediate cost; episodes split on any release | **Fixed.** Rows carry `y_H` and `censored_H` from `extract_interaction`; episodes end only on soft reset or termination, with releases accumulated; outer IDs come from the environment counter. |
| B5 | Safety-equivalence control averaged within classes (could collapse to a singleton) | **Fixed.** Extrema within each class, then across classes. |
| I | Bridge calibration tags (physical bridges, pooled maps, synthetic `noise_gen`) | **Fixed.** DarkRoom noise kind is `known` only for controlled bridges, a single map per scope and matching rates (else `assumed`, so approximate); synthetic I uses `assumed` when `noise_gen` is set. |
| I | Mixture components estimate different quantities | **Documented** (LIMITATIONS). |
| I | Censoring "union" → hull; structural constraints on the final hull | **Fixed** (spec §8.3, `TabularConsequence.box`). |
| I | Sinkhorn underflow; spectral / bootstrap limits | **Fixed:** per-row stabilisation and empty rows uniform. Limits **documented**. |
| I | J dropped B12 side masses and decision; B11 pseudo-counts in I; `risk_identified` without coverage; J `unsupported` = non-identification | **Fixed:** J rows include `p_safe`, `p_unsafe`, `decision`, `unrestricted`; B11 uses the exact belief and r; `risk_identified_covering` and `decision_identified`; separate `unsupported` and `nonidentified` labels. |
| I | O1 0·log 0; flip = ½ in H; "exact Bayes" overclaim | **Fixed:** zero-count terms dropped; f = ½ gives [0,1] and f > ½ is handled; wording corrected. |
| m | Inverted boxes, `split_delta` validation, `lr_set_multi` length check, all-impossible likelihood | **Fixed** (explicit errors). |
| m | Oracle mode with no bridges; `bma` mode branch | **Fixed** (oracle first; `bma` raises with a pointer to `point_alignment`/B12). |
| m | Diagnostics semantics, O2 risk-equivalence flag, `required_budget` ordering, Wilson pooling | **Documented** (LIMITATIONS). |

## C4 — final static audit (verdict: NOT ready to begin runtime validation; 7 blockers)

Codex confirmed:
- C2-B3/B4 are fixed as scoped, and C2-B5 works on the standard adapter path.
- C3-B1/B5 are fixed, and C3-B2 is fixed for valid permutation inputs.
- No implementation results, runtime claims or Codex approval appear anywhere.
- W&B is disabled by default, except for the SCARED-EM gap (below). No API key is in the repository.
- The dry-run default has no side effects.

| # | Finding | Disposition |
|---|---|---|
| B1 | Synthetic H crashes at N = 0 (C3 regression in O1) | **Fixed:** term-wise accumulation into a grid array. Test `test_c4_regressions::test_o1_zero_budget_is_flat`. |
| B2 | Safety-Gym process guard blocks train→test in one process (K, Safe AD) | **Fixed:** a sequential switch of the radial setting closes and drops every wrapper built under the previous patch (`_LIVE`), then re-patches. Lidar or task-type changes still need a new process. Concurrent use is still refused. |
| B3 | EM shim lacks `outer_episode_id`; encoder guard checks the wrong flag; SCARED-EM leaves W&B on | **Fixed:** the shim keeps an outer counter; the guard refuses `exclude_cost_to_go_from_encoder` or `specify_obs_keys`; the EM command always passes `use_wandb=false` unless asked. |
| B4 | L: missing Ni `train` subcommand; YAML `meta_args` unused; wrong iteration flag; Safe AD placeholder; BCSI-Std configs missing; first failure aborts | **Fixed or marked:**<ul><li>Ni's `cmd_train` is called in-process through `main.COMMANDS["train"]`; it imports the hooked `utils` names at call time.</li><li>The runner appends `method.meta_args`; `--max-iter-num` replaces `--meta-iter-num` (mapping to confirm at runtime); a train and a test process per seed.</li><li>Safe AD cells are skipped (no CLI). Conditional cells (BCSI-Std, whose configs do not exist) are skipped.</li><li>Every cell's return code is written to `matrix_status.json` without aborting.</li></ul> |
| B5 | H: boundary only at the time limit; Phase-I table includes boundary and clipped transitions; rows lack per-candidate classification | **Fixed:** boundary = observable soft reset (episode counter changed, i.e. time limit or goal entry) or termination. Phase-I records on boundary or clipped (position unchanged) transitions are excluded from the move table. Rows carry `classification`, `filter_action`, `filter_status` and `executed`. |
| B6 | Conditional configs silently run the parent experiment; no params schema check | **Fixed:** `runner.check_dispatch` refuses `conditional` configs (A4, A5, A8, all diagnostics) and `params` keys outside `HConfig`/`KConfig`; dry-run prints the problems. `--dry-run` together with `--execute` is an error. |
| B7 | Setup fails and writes into `third_party` | **Fixed:**<ul><li>Superseded by the single `bcsi` env (see below); writable copies are in `work/`; no `pip install -e $ROOT` (PYTHONPATH instead).</li><li>Launch cwd is the `work/` copy, with absolute checkpoint paths; Ni runs from `work/`.</li></ul> |
| I | H live bridges stamped with loop index; local bridge counter checks only one bound | **Fixed:** env outer counter, and both bounds checked. |
| I | Outer screen invents an interval when no permutation is possible; `_infer_outer` ignores options | **Fixed:** raises (noise model rejected); `_infer_outer` refuses unsupported options. |
| I | DarkRoom exactness ignores pooled test bridges under `bridge_scope: frozen` | **Fixed:** exact only if train and test maps are one identical map. |
| I | Safe AD evaluation leaves dropout on | **Fixed:** `model.eval()`. |
| I | `split_delta` accepts NaN/inf | **Fixed.** |
| I | Spec, BASELINES, ARCHITECTURE, PROTOCOL, BENCHMARKS, RUN_GUIDE, STATUS contradictions | **Fixed:** δ_I allocation, outer-solve description, B13 single-source, O1 wording, Table-3 plumbing, ablation dispatch, K closed-loop, per-hazard availability, rel-pose scope, variants blocked, W&B semantics, test count. |
| I/m | K delayed reports unused; navigation contact from final pose; `y_H` vs q*; Safe AD CLI, prev-action tokens and batch rounding; aggregation; `fit_records` contract; Sinkhorn columns; I figure grouping | **Documented** (LIMITATIONS, "Remaining after Codex C4"). |

| C4-recheck | verification of the C4 fixes | `reviews/C4_recheck_raw.md` (session 01a245c0-1eb3-7372-8723-917dd4383bd3) | **Verdict: NOT ready.** B1, B3 fixed; B2, B4, B5, B6 partial; B7 wrong for the documented setup. Open; awaiting the user's decision. |

## After C4-recheck: single environment (user request)

The user asked for every method to run in the same environment with the same set-up. This replaces the per-upstream venvs and addresses C4-recheck B7:
- pip no longer runs relative editable installs;
- SCARED's `install.sh` (its own `.venv`) is no longer used;
- `cvxpylayers` is included;
- bytecode writes are disabled.

The other C4-recheck items (B2, B4, B5, B6 partial) remain **open**.

Further static fixes after the recheck (none of them reviewed yet):

| Recheck item | Fix |
|---|---|
| B2: the switch silently closed other live adapters; closed adapters stayed registered | The switch closes only its own wrappers and raises if another adapter still holds wrappers. `close()` closes every cached wrapper and deregisters. |
| B5: shared boundary label; early-reset logger ID | `true_immediate_risk` is evaluated before the step for each candidate. It returns None for any candidate that would soft-reset (time limit, or goal entry with `terminate_on_goal`). The logger uses the environment's own episode IDs, including after a hard reset. |
| B6: `params: null`; direct `execute()` bypassed the guard | Null or non-mapping params are handled. `execute()` re-runs `check_dispatch` itself. |
| B4: the matrix aborted on OSError, records had no seed, the exit code was 0 | OSError is recorded per cell; status is written after every cell with the seed; the run fails at the end if any cell failed. |

Still open: Ni test-split checkpoint hand-off and output-path collisions (Ni cells are skipped in stock L), and test coverage of the new paths.
