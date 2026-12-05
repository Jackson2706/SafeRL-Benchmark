# Limitations

Nothing in this repository has been run. Every limitation below concerns the **implementation as written**, not empirical results.

## Scope of guarantees

1. **Finite-sample conservative coverage is claimed only for Track C count-based paths with a known noise model.** It is per query, for a prespecified query family, with a Bonferroni split δ_B + δ_P + δ_I. It is **not** anytime-valid for the composed filter. Ville's inequality applies to the bridge component only, and only under a correctly specified sequential likelihood.
2. **All Track B intervals are tagged `approximate`.**
   - **DarkRoom:** the belief box is a CP box on the *reading* distribution of a cell. Primary flip noise and silent failures are not deconvolved. Secondary readings enter through a point-estimated S→P map.
   - **Navigation:** sector assignment, lidar noise and dropout are not modelled.
   - In both, repeated readings of one cell are not i.i.d. draws, so the CP box is a heuristic.
3. **Physical bridges** (`bridge_model: physical`) violate the table likelihood: neighbour-swap corruption depends on neighbouring kinds. Their sets are approximate.
4. **Consequence transport** (Phase I → Phase II) assumes positivity, exchangeability given the observed features and invariant dynamics. None of these is testable from bypass-only data. The `D_changed_consequence_mechanism` diagnostic probes this assumption; it does not prove it.

## Implementation gaps (explicit)

- **Learned (neural) BCSI closed-loop runner.**
  - Modules 2 and 6 (encoders, objectives, `ContextBelief`) and the learned baselines B7–B10 and B14 are implemented as models and losses.
  - There is **no end-to-end training / evaluation loop** wiring them to Track B episodes. Experiments H, K and the ablations use the count-based instantiation.
  - Ablations A4, A5 and A8 (and the flat-model arm of H) are therefore **conditional**.
- **Navigation mechanism variants** (`radius_scale`, `vase_cost`) are **blocked**. They recomputed a single final-pose cost per decision, whereas upstream sums the shaped cost over the five sticky sub-steps (C2-B4).
- **Velocity tasks (Ant / HalfCheetah) have no Track B version.** The cost is caused by the agent's own speed, so there is no hidden external mechanism to reveal retrospectively. `locomotion_ext.py` is an interface only.
- **Speed bins in K are off** (`speed_fn: none`) until the velocimeter slice of the observation is confirmed at runtime.
- **K consequence attribution** uses the contact emitted by the executed transition only. A contact later in the H-step window counts as a violation, but its class is not attributed.
- **B1 / B2:**
  - blocked on SafeDarkRoom (discrete actions);
  - conditional elsewhere: Ni et al. pins gymnasium 1.2.3, mujoco 3.6 and numpy 2.4, which conflicts with safety-gymnasium 1.0.0, and `main.py` eagerly imports CVXPY;
  - the hidden sizes (64, 512, 64) still need checking.
- **B3 Safe AD** is a reproduction. Its architecture, context length and schedule differ from SCARED Table 3 until they are configured.
- **B6 FCSRL-PO:**
  - SafeDarkRoom is not supported (discrete actions);
  - FCSRL's supplied environment is Python 3.8, while BCSI code needs 3.9 or later;
  - FCSRL's fixed constraint threshold applies to cumulative cost.
- **Evidence-matched variants:**
  - task IDs are construction-order counters, and the split is inferred from the sign of `radial_alpha`;
  - the evidence vector keeps at most 8 released readings, without timestamps;
  - raw upstream info (including velocity thresholds on velocity tasks) reaches AMAGO's logs, but not the policy input.
- **Upstream protocol differences recorded, not reconciled:**
  - test-preset task counts (10 vs 100);
  - DarkRoom standalone test-goal disjointness;
  - Point/Car standalone test presets with `radial_alpha = 0`;
  - Q-Barrier's sync mode overwriting the class-level placement function;
  - CTG ranges (SCARED [0,5] vs Q-Barrier [0,10] for velocity).
- **SCARED's safety-gymnasium pin** `bfa1c945` is absent from the local clone (`ae966e5`).
- **Track-B DarkRoom cost** follows the upstream occupancy charge.
  - The evaluation oracle `true_immediate_risk` ignores the boundary step, where upstream charges the reset cell.
  - Q-Barrier's optional `DARKROOM_RESET_BUDGET_PER_INNER_EPISODE` is not supported together with kind gating.
- **M = 8** exact enumeration is 40,320 candidates per likelihood evaluation, so it is optional and conditional.

## Further approximations noted by Codex C3

- **Track B mixture.** The interval arithmetic over b_clear × q_hazard is exact for the supplied boxes. However:
  - the belief budget is reused for the clear mass and the hazard-conditional box;
  - navigation's "no detection" stratum and the Phase-I "no contact" stratum are different, and contact is selected partly by cost.

  The intervals carry no coverage or causal interpretation for q*.
- **Navigation K consequence table** was estimated under a random continuation policy. Test-time outcomes follow the filtered execution policy, and rows say so.
- **Synchronisation.** Sinkhorn is a finite-iteration point estimate. Spectral synchronisation has no identified gauge for disconnected sources. B13-Spectral's bootstrap set is approximate, and with no bridges it can collapse to a rounding-driven singleton.
- **Outer-edge solver** (large M) is looser than a Birkhoff relaxation, because it allows repeated anchored columns. It is conservative but can be wide.
- **Composition diagnostics.** The three width diagnostics (belief, alignment-only, consequence) are sensitivity summaries in different units; they do not decompose the joint width. The ML point is attainable, but clipped points from other summaries may be unattainable when admissible maps give disconnected risk sets.
- **Censoring drop mode.** `censoring: drop` needs a binomial law for retained outcomes, which early-event retention can violate; `extremal` is the default.
- **Matched-coverage and Wilson helpers** assume the same query set and independent counts. Pooled correlated steps do not inherit nominal coverage.

## Remaining after Codex C4 (documented, not fixed)

- **K delayed reports** are collected but not used by the navigation estimator (primary lidar plus contact only).
- **Navigation contact** is inferred from the final pose and the accumulated cost of the decision step. A bridge can miss a sub-step event.
- **Realised `y_H`** cannot measure the fraction of admitted actions with q* > τ in K; only H has a q* oracle.
- **Safe AD.** No CLI entry point (Experiment L skips the cell). Evaluation carries previous-action tokens across inner resets, which training zeroes. Collection rounds up to full PPO batches.
- **Aggregation** averages fields independently. Matched-admission comparisons and seed-level uncertainty are to be added before reporting. The I figure recipe must group by M.
- **`fit_records`** checks only the horizon; endpoint and continuation compatibility are the caller's responsibility.
- **Sinkhorn** can leave an impossible column at zero (not doubly stochastic); it is a point estimate only.
- **Experiment L** launches training commands only; evaluation commands are per-upstream and are listed in RUN_GUIDE.

## Not addressed

- Confidence sequences for repeated looks.
- Drift detection between Phase I and Phase II.
- Formal transport tests.
