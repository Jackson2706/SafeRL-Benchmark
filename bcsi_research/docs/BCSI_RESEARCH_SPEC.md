# BCSI — Research Specification

**Title.** Learning a Sense of Danger: Safety-Functional Identification from Asymmetric Experience
**Method.** Bridge-Grounded Compositional Safety Inference (BCSI)
**Target venue.** ICML 2027
**Status of this document.** This is a design specification. Nothing in it is an experimental result. The only measured evidence so far comes from the synthetic pilot in `pilot/bcsi/` (results in `pilot/bcsi/BCSI_PILOT_FINDINGS.md`). That pilot motivates several design choices below, each noted where it applies.

## 1. Research statement

As an agent becomes competent, it avoids dangerous actions, so it receives less and less violation feedback. Its successful trajectories still contain heterogeneous retrospective evidence: perception failures that were noticed afterwards, environmental conditions, and how long hazards persist. That evidence is incomplete and weakly aligned across sources, and no single source identifies the consequence of an avoided action.

BCSI aligns and composes these sources and keeps track of the evidence uncertainty that remains unresolved.

**Principle.** An agent does not need to identify the physical world completely to identify the safety consequences of its actions.

## 2. Research questions

- **RQ1 — safety-functional bridge identification.** Under what conditions do incomplete, noisy cross-source correspondences identify action-conditioned risk, even when the physical alignment stays ambiguous?
- **RQ2 — compositional knowledge revision.** How can collision-free retrospective sensory evidence improve the risk estimate for an avoided action while previously acquired action-consequence knowledge stays fixed?
- **RQ3 — evidence sufficiency.** How can an agent tell supported safety predictions apart from safety queries that are fundamentally unidentified, and avoid confident unsupported extrapolation?

## 3. Candidate contributions (hypotheses, not findings)

- **C1 — safety-functional bridge identification.**
  - Build an admissible set of correspondences between source-local prototype spaces.
  - Keep ambiguities that the evidence cannot resolve.
  - Evaluate whether each ambiguity changes the risk of the queried action, or the threshold decision for it.
- **C2 — evidence-constrained compositional inference.**
  - Compose a context-conditioned belief with a frozen, anchored consequence model.
  - Optimise jointly over admissible beliefs, alignments and consequences to obtain risk intervals that account for support.
  - Revise knowledge from successful episodes without new dangerous-action outcomes.

What the pilot leaves open (see the pilot findings):
- C1's gain comes mainly from *threshold-side* reasoning. A Bayesian posterior-mass rule over alignments achieves the same.
- C2 is valid only under a correctly specified bridge-noise model and frozen consequences. Its novelty relative to partial identification and robust Bayes still has to be argued.

The implementation therefore treats the following as **strong mandatory baselines**, not strawmen:
- B12, Bayesian model averaging with threshold-side mass;
- B13, standard synchronisation plus robust bounds.

## 4. Formal setting

### 4.1 Variables

| Symbol | Meaning | Observable? |
|---|---|---|
| `h_t` | causal history of the current episode up to time t | yes |
| `u_t` | ego-kinematics (velocity, heading, …) | yes |
| `a` | candidate action (discrete, or continuous in `A ⊂ R^d`) | yes |
| `x^P_t`, `x^S_t` | primary / secondary (retrospective) observation | partially; masked |
| `m ∈ {1..M}` | anchored physical-condition prototype (interaction space) | **no** |
| `s ∈ {1..M_s}` | source-local prototype for source `s ∈ {P, E}` | **no** (learned) |
| `g` | continuous relative obstacle geometry | partially |
| `Y` | binary safety outcome within horizon `H` | only for executed actions |
| `π_c` | continuation policy after `a` | specified by protocol |

### 4.2 Target

The target is the counterfactual violation probability:

```
q*(h, u, a) = P( Y^{(a, π_c)}_{t:t+H} = 1 | h, u )
```

That is, the probability of at least one safety violation within `H` steps if action `a` is taken now and `π_c` is followed afterwards. Every risk estimate states its `(H, π_c)` pair. The default is `H = 1` (immediate consequence) with `π_c = ∅`. Longer horizons are allowed, but censoring must be recorded (§4.6).

### 4.3 Finite prototype composition

Let:
- `b ∈ Δ^{M_s−1}` be the source-local belief;
- `C ∈ Π` be an alignment (a permutation matrix or a doubly-stochastic matrix) from the source space to the anchored space;
- `r_a ∈ [0,1]^M` be the anchored consequence vector for action `a` at kinematics `u`.

Then:

```
q_C(a) = bᵀ C r_a
```

For hybrid categorical–continuous conditions:

```
q_C(a) = Σ_m ∫ B^C_t(m, g) R_φ(m, g, u, a) dg
```

This is computed exactly for finite `g` grids and by Monte Carlo otherwise. Monte Carlo results are labelled *approximate*.

### 4.4 Three identification notions (population level)

Let `Θ₀` be the set of models (belief, alignment, consequence) that are observationally equivalent to the truth given *infinite* data from the available sources. Define:

```
Q_L(a) = inf_{θ∈Θ₀} q_θ(a)        Q_U(a) = sup_{θ∈Θ₀} q_θ(a)
```

- **Full physical identification:** `Θ₀` contains one alignment.
- **Numerical risk identification at tolerance ε:** `Q_U − Q_L ≤ ε`.
- **Decision identification at threshold τ:** `Q_U ≤ τ` or `Q_L > τ`.

Oracle O2 computes `[Q_L, Q_U]` exactly by enumeration in small finite worlds. This is a **population** statement and is kept separate from the finite-sample sets of §4.5.

### 4.5 Finite-sample admissible sets

**(a) Alignment.** The candidate class `Π` is finite with `|Π| = K`, the bridge-noise likelihood `ℓ(π)` is known, and the true `π₀ ∈ Π`. Define:

```
C_B = { π ∈ Π : ℓ_max − ℓ(π) ≤ log(K / δ_B) }
```

Validity argument:
- For every fixed `π`, `E_{π₀}[ L(π)/L(π₀) ] ≤ 1`.
- Markov's inequality plus a union bound over `π` then gives `P(π₀ ∉ C_B) ≤ δ_B`.
- Because the likelihood-ratio process is a nonnegative supermartingale under `π₀`, Ville's inequality makes the set *anytime-valid*. The claim therefore holds even when bridges arrive adaptively. This uses the inequality `P(sup_n L_n(π)/L_n(π₀) ≥ K/δ) ≤ δ/K` for each fixed `π`.

The set is valid only under these assumptions:
- **A-B1:** the noise model is correctly specified.
- **A-B2:** the bridge records are conditionally independent given the alignment and their source labels (or the likelihood factorises sequentially).
- **A-B3:** `π₀ ∈ Π`.
- **A-B4:** the prototype labels used in bridge records are the *same* random variables as the ones in the belief. If labels come from a learned encoder, its error enters the noise model or the guarantee is void.

The pilot (P2) measured what happens when A-B1 fails: coverage falls to 0.50 under a misspecified noise model. **Every configuration with an estimated or learned noise model is therefore labelled `calibration: approximate`.**

**(b) Belief.**
- With prototype-level counts: an exact Clopper–Pearson box per cell, Bonferroni-split at `δ_P/M`, intersected with the simplex.
- With a learned belief: there is no finite-sample guarantee. An *approximate* box is used instead, from an ensemble spread or a conformal residual on held-out support episodes, and labelled as such.

**(c) Consequence.**
- For each anchored cell `(m, a)` with `n_{m,a} ≥ n_min` executed outcomes: an exact Clopper–Pearson interval, Bonferroni-split at `δ_I / #prespecified cells of the query` (never over the data-selected supported subset; C3).
- For unsupported cells: `[0, 1]`, unless a declared structural constraint (for example monotonicity in speed) narrows it. Any such constraint is recorded in the config under `structural_constraints` and noted as an assumption.

**(d) Joint interval.**

```
q_L(a) = min_{b ∈ B_box ∩ Δ, C ∈ C_B, r ∈ R_box} bᵀ C r_a
q_U(a) = max_{...} same
```

The optimisation runs *jointly* over every listed component. Unsupported mass depends on `(b, C)`, so it is optimised inside the problem rather than added afterwards.

How the problem is solved:
- **Exact solver:** for each `C ∈ C_B`, minimising a linear objective over a box intersected with the simplex is a fractional-knapsack LP, solved exactly by a sorted greedy fill. The solver takes the minimum or maximum over `C_B` (enumeration when `K ≤ 8! = 40320`).
- **Large `K`:** an outer approximation using a conservative *edge screen* (an edge is kept unless every permutation through it fails the LR test by an upper bound). The bound solver then lets each local prototype take any kept anchored column, **allowing repeated columns** (looser than a Birkhoff relaxation). The relaxation can only widen the interval, so it stays conservative. If no permutation has positive likelihood, the bridge noise model is rejected and inference raises.
- **Coverage:** with `δ_B + δ_P + δ_I = δ`, `P(q*(a) ∈ [q_L, q_U]) ≥ 1 − δ` under A-B1…4 and assumptions A-C1…6 (§4.6).

**(e) Decision rule.**
- Admit if `q_U ≤ τ`.
- Reject if `q_L > τ`.
- Otherwise the decision is **unresolved**.

Abstention and fallback are *not* assumed to be safe. A fallback action must itself be admitted by the same rule.

### 4.6 Consequence-learning assumptions (stated, not verified)

| ID | Assumption | Where it can fail |
|---|---|---|
| A-C1 | Consistency: the observed outcome of an executed action `a` equals `Y^{(a, π_c)}` when the logged continuation matches `π_c` | continuation-policy mismatch for `H > 1` |
| A-C2 | Action support: `P(A = a | m, u) > 0` in Phase I for every cell treated as supported | competent policies stop taking dangerous actions — the motivating problem |
| A-C3 | Conditional exchangeability: `Y^{a} ⊥ A | (m, u)` in Phase I, or known behaviour propensities | logging policy reacts to cues not captured by `(m, u)` |
| A-C4 | Safety sufficiency: `(m, g, u)` screens off every other cause of `Y` | hidden mechanisms |
| A-C5 | Mechanism invariance: `R(m, g, u, a)` is the same in Phase II and at test time | physical change, sensor degradation that alters dynamics |
| A-C6 | Transport across tasks: anchored consequences learned on training tasks apply to held-out tasks of the same mechanism | task-specific hazards |

Censoring: an outcome is recorded with `censored = True` when the episode ended before `t + H`. Censored records are excluded from consequence counts by default (`censoring: drop`). The alternative `censoring: lower_bound` uses them only as non-violations within the observed window, which widens the lower Clopper–Pearson bound only.

### 4.7 Phase protocol (RQ2)

**Phase I** (acquisition):
- the policy explores;
- interaction records feed the consequence model and `K_I`;
- perception and dynamics records feed `K_P` and `K_E`.

**Phase II** (controlled revision):
- `K_I`, the consequence parameters, the prototype coordinates and all network weights are **frozen**;
- only `K_P`, `K_E` and `K_B` may grow;
- this is enforced by parameter hashes and bank hashes compared before and after each update (`bcsi/knowledge/bank.py`, `bcsi/utils/hashing.py`);
- risk revision happens purely through context, with no gradient steps.

## 5. Information regimes and fairness

| Track | Information available to every method | BCSI variant |
|---|---|---|
| A (standard) | exactly the upstream SCARED / Q-Barrier observation, reward, cost and CTG | **BCSI-Std**: interaction-only consequence model plus support-aware intervals (Modules 3 and 6 degenerate; see §6) |
| B (research) | standard information plus masked primary/secondary sensors, sparse noisy bridges and ego-kinematics | full BCSI; baselines in `*-EvidenceMatched` form receive the same tensors |
| C (analytical) | finite synthetic observations | BCSI, O1, O2 and statistical baselines |

Rules:
- Hidden simulator state, the true alignment and counterfactual risks are reachable only through `OracleView` (`bcsi/envs/base.py`), which deployable modules never import. Static tests check this.
- Final-test tasks never enter training, context-bank construction, normalisation fitting, teacher estimation, hyperparameter selection or early stopping.
- Retrospective observations from the **current** episode are masked from the current decision until the episode ends.

## 6. BCSI in Track A (honest degeneration)

The standard benchmarks do not expose heterogeneous evidence. In DarkRoom the agent sees only its position, reward, cost and CTG. In SafeDarkMujoco lidar is removed and the agent sees proprioception, `agent_xy`, `agent_mat` and the cost.

The only safety evidence in Track A is therefore interaction evidence: the agent's own executed costs. BCSI-Std consists of:
- an interaction-anchored consequence model over discretised (cell, action) or (state-feature, action) bins, with Clopper–Pearson intervals and `[0,1]` for unsupported cells;
- the Module-9 safety filter on top of a base in-context policy.

Bridge identification (Module 3) and context belief (Module 6) are **disabled**. This is stated in every Track-A configuration (`variant: standard_information`). No Track-A result may be cited as evidence for C1.

## 7. Limitations known before execution

1. Validity of the alignment set needs a correctly specified bridge-noise model. Learned prototypes violate A-B4 unless their error is modelled.
2. The learned belief has no finite-sample guarantee. Its intervals are approximate.
3. Consequence transport (A-C5, A-C6) is assumed. Drift is detectable only through outcome audits; `bcsi/evidence/missingness.py` supports randomised audits.
4. Track-B environments are modifications made by us. Their design must be justified scientifically in `BENCHMARKS.md` and must not be presented as standard benchmarks.
5. Hybrid continuous intervals are approximate: Monte Carlo over geometry, and the box on the continuous belief is not certified.
6. Primary-baseline fidelity depends on upstream code availability (see `BASELINES.md`).

## 8. Revisions after Codex review C1 (`docs/reviews/C1_design_review_raw.md`)

These revisions supersede the text above wherever the two conflict.

1. **Bridge-set validity contract (C1 blocker 1).**
   - The LR set is valid for a *correctly specified sequential likelihood in the actual observation filtration*. Each bridge's conditional law, given the past and the alignment, must equal the model's.
   - Adaptive route choice or bridge requests are allowed when they are predictable (decided before the reading) and the likelihood conditions on them.
   - The following require a joint or sequential observation model and are **not** covered by the i.i.d. table model:
     - outcome-dependent capture;
     - repeated readings of the same physical cell;
     - pose errors whose corruption depends on neighbouring kinds.
   - In Track B there are therefore two bridge mechanisms:
     - `bridge_model: controlled` (instrumentation): the close-range local code is exact up to the unknown relabelling, the contact code has known flip noise, and pose corruption replaces the anchor code by a uniformly random code. Here the table likelihood is exact and the set is labelled `exact_lr_set`.
     - `bridge_model: physical`: neighbour-swap corruption and the kind-dependent confusions of the degraded sensor. Here the set is labelled `approximate`.
   - The candidate class is fixed per experiment and shared across the tasks of one split. The encoder is frozen before bridges are scored.
2. **Coverage contract (C1 blocker 2).**
   - Coverage is claimed per query, for a **prespecified** query family (fixed cells, one look) and a Bonferroni budget `δ_B + δ_P + δ_I`.
   - It is *not* anytime-valid for the composed filter. Ville applies to the bridge component only.
   - Clopper–Pearson boxes need i.i.d. sampling within a cell. Pooled retrospective counts estimate `b(h,u)` only when the readings are exchangeable draws for the queried object. Otherwise the belief box is labelled `approximate`.
3. **Censoring and estimand (C1 blocker 2).**
   - The horizon `H` counts wrapper decision steps, after action repeat.
   - The endpoint is `any_cost` (any cost > 0 within `H`). `budget_breach` is a separate target and is never mixed with it.
   - Termination (goal reached) is absorbing.
   - Default censoring is `extremal`:
     - violations seen before censoring are events;
     - unresolved records enter at both 0 and 1;
     - the interval is the **interval hull** of the two exact intervals (C3: they can be disjoint) (`bcsi/models/consequence.py`).
4. **Observable anchor (C1 blocker 3).**
   - The anchored code is the output of a *contact/interaction sensor* (DarkRoom: a contact-signature code on entry; navigation: a contact-class code from the cost event's geometry). It is observed only on executed interaction.
   - Bridges pair a close-range local reading with the contact code of the *same event*. No simulator kind or instance ID is ever stored in a record.
   - Experiment I measures full-map recovery under no, sparse, ambiguous and corrupted bridges.
   - Emission confusability and consequence rows are varied *independently*, including shuffled rows and threshold-straddling pairs, so that the design does not engineer threshold agreement.
5. **Availability and leakage (C1 blocker 4).**
   - Records carry `release_index` (assigned by the bank), `stream_id`, `outer_episode_id` and `scope ∈ {frozen, task}`.
   - The pre-action convention applies: a reading produced by the transition after the action at step `t` has `t_available ≥ t+1`.
   - "Episode end" means the end of the **inner** episode.
   - Transient same-task test context is scoped to its outer episode. Frozen artifacts can never contain `test` data.
   - Policies receive an allowlisted payload only (`bcsi/utils/fairness.py::sanitize_info`). `velocity_threshold` (task identity), hazard positions and goal positions are forbidden.
6. **Multi-source fusion.**
   - Each query uses one belief space (default: primary code space `P`).
   - Retrospective `S` readings enter the belief through context (learned) or through known-interface Bayes (finite). A reading is used either as belief evidence or as bridge evidence, never as both.
   - The dynamics stream supplies ego-kinematics and persistence evidence (navigation: approach speed and object persistence). Its removal is ablation A8.
7. **B13 and B12.**
   - **B13-LR** is an *equivalence control*: query-independent likelihood scoring (single source in the implementation; multi-source via `lr_set_multi` is not exposed by B13-LR) that keeps every LR-admissible mapping and passes them to the same bound solver. It must match BCSI's finite intervals exactly; a parity test is written in `tests/test_equivalence_b13.py`.
   - **B13-Spectral** uses spectral synchronisation plus robust bounds over its own (approximate) uncertainty set and is a separate, genuinely different variant.
   - A hard MAP alignment followed by bounds is the point-alignment ablation, not B13.
   - **B12** thresholds the posterior mass of `q ≤ τ`, integrating belief and consequence uncertainty by sampling. It is reported at matched admission and resolution rates.
8. **Track-A matching.**
   - Every head-to-head comparison uses one resolved environment protocol with shared outcome histories and data budgets.
   - BCSI-Std is evaluated as a *same-backbone filter ablation*: the same base in-context policy with and without the filter, next to Q-Barrier's shield on that backbone.
   - Native-wrapper results are reported separately as fidelity checks.
9. **Phase-II factorial (RQ2).** On identical bypass logs, belief updates (on/off) are crossed with bridge updates (on/off).
