# Baselines

No baseline has been trained or evaluated. Every entry is "implemented / statically reviewed / awaiting runtime validation" unless marked **conditional** or **blocked**. The catalogue in code is `bcsi/baselines/__init__.py::METHODS`.

**Naming rule.**
- An original method name (SCARED, Q-Barrier, SafeMeta, ...) is used only when the upstream code is run unchanged.
- Adaptations carry a suffix: `-EvidenceMatched`, `-PO`, `(Ni et al. implementation)` or `(reproduction)`.
- Results from adapted and original variants are never pooled.

## 1. Primary Safe RL baselines

| ID | Method | Source | Integration | Tracks | Status |
|---|---|---|---|---|---|
| B1 | MAML + penalty | Ni et al. `constrained-meta-rl-locomotion@4696ebf` `algos/MAML_constraint.py` (derived from Xu & Zhu) | `scripts/upstream/run_safe_meta.py` replaces module hooks (`create_sigle_envs`, `create_env_parameter_list*`, `compute_task_reward_cost`, `collect_trajectory` wrapper); `MetaTaskEnv` view of our adapters | A (Point, Car, Ant, HalfCheetah) | **conditional** (dependency pins, CVXPY import); **blocked** on SafeDarkRoom (code reads `action_space.shape[0]`) |
| B2 | SafeMeta | same repo, `algos/SafeMeta.py` | same | same | same |
| B3 | Safe AD | **reproduction** (no public code; SCARED/Q-Barrier ship only plotted values) | `bcsi/baselines/primary/safe_ad/{ppo_lag,data,cdt,train}.py` | A, B | conditional (fidelity: see §4) |
| B4 | SCARED | official `SCARED@4d6ac5b` | `upstream_launch.build_upstream` → upstream `crl2_*.py` (shared `bcsi` env, work/ copy) | A | implemented |
| B4-EM | SCARED-EvidenceMatched | official algorithm + our observation key | `scripts/upstream/train_evidence_matched.py` (Hydra compose + patched `CostWrapper`/`MujocoWrapper` factory) | B | implemented |
| B5 | Q-Barrier | official `q-barrier@622d9b9` (`use_shield=true`) | as B4 | A | implemented |
| B5-EM | QBarrier-EvidenceMatched | as B4-EM | as B4-EM | B | implemented |

SCARED's paper uses the original Xu & Zhu implementations for B1 and B2, which are not public. B1 and B2 results are therefore labelled "(Ni et al. implementation)".

## 2. Scientific baselines

| ID | Method | Code | Information | Output calibration |
|---|---|---|---|---|
| B6 | FCSRL-PO | unmodified `fcsrl` package + `bcsi/baselines/fcsrl_po.py` (history stack k=8, CTG appended; Track B appends the evidence vector) | same observations as BCSI (Track B) | n/a (policy) |
| B7 | Flat context Transformer | `contextual.ContextRiskModel(aggregator="flat_transformer")` | same tensors as learned BCSI; trained on executed outcomes only | point |
| B8 | DeepSets | `aggregator="deepsets"` | same | point |
| B9 | Attentive neural process | `aggregator="anp"` | same | point (latent sampling) |
| B10 | Contrastive alignment + conformal critic | `ContrastiveAligner` + `split_conformal_band` | bridges + executed outcomes | outcome band, **not** a risk-coverage guarantee |
| B11 | Hard synchronisation + point risk | `statistical.b11_hard_sync_point` | same counts as finite BCSI | point |
| B12 | Bayesian model averaging | `statistical.b12_bma` | same counts; explicit priors | credible interval; threshold-side posterior-mass decision |
| B13-LR | Synchronisation + robust bounds (LR) | `statistical.b13_lr` | same | **identical to finite BCSI** (equivalence control; parity test `tests/test_equivalence_b13.py`) |
| B13-Spectral | Spectral sync + bootstrap set + robust bounds | `statistical.b13_spectral` | same | approximate |
| B14 | Deep-ensemble critic | `contextual.EnsembleCritic` | same | approximate (member min/max) |

## 3. Internal controls and references

| ID | Purpose |
|---|---|
| `C_frozen_context_free` | Phase-I predictor without context, frozen. |
| `C_context_free_replay` | The same predictor with Phase-II replay on executed outcomes. Under bypass-only Phase II it never sees avoided actions. |
| `C_mlp_aggregation` | Context aggregation by MLP (A5 analogue for the learned path). |
| `C_known_alignment` | Composition with the true alignment (oracle diagnostic). |
| `C_risk_weighted_sync` | Alignment chosen to minimise risk: a failure-mode demonstration. |
| `C_safety_equivalence` | Aggregation over safety-equivalent alignments. |
| O1 | Known-interface probabilistic composition: exact posterior over the reading model, grid quadrature for the hazard rate, frozen plug-in consequence means; not fully Bayesian in r (`oracles/o1_known_interface.py`). |
| O2 | Exact partial-identification region (`oracles/o2_partial_id.py`). |

## 4. Fidelity notes (from Codex C2; see CODEX_REVIEW_LOG.md)

**B1 / B2.**
- SCARED Table 3 values are written as `meta_args` in `configs/methods/b{1,2}_*.yaml`; the Experiment-L runner appends them to the launcher's argv. The mapping of Table 3 "meta iterations" to Ni's `--max-iter-num` is an interpretation to confirm at runtime.
- The hidden sizes (64, 512, 64) still need to be checked against the Ni et al. policy class.
- Same-task inner-episode adaptation: `MetaTaskEnv` continues through a task's K inner episodes and does not rebuild the environment.

**B3.**
- Training RTG defaults to the whole-episode return (SCARED App. C, `rtg_mode`).
- Test-time RTG = max(0.1, CTG/CTG_max), using the environment's own CTG.
- Architecture, context length and schedule are configurable and differ from SCARED Table 3 until they are set at runtime validation.
- PPO-Lag data-collection steps are reported separately.

**B4-EM / B5-EM.**
- **Evidence vector:** fixed size; at most 8 released readings, with no timestamps or audit flags (see `evidence_matched.py`).
- **Construction:** the split is inferred from the sign of `radial_alpha`, and task IDs are construction-order counters.
- **Info and observations:** raw upstream info is passed through for AMAGO; this is a logging exposure, not a policy input. The launcher refuses configs that restrict observation keys.

**B6.**
- Continuous actions only.
- FCSRL's fixed constraint threshold applies to cumulative cost, and FCSRL bootstraps across inner-episode boundaries while the history is cleared. It is therefore a distinct adaptation protocol, reported as such.
