# C6 independent diagnostic-plan review

## Blockers

- **B — Density and credit assignment.** The proposed terminal-to-dense contrast changes checkpoint count, gradient distance, and auxiliary weight together. W=10 detaches both LSTM states at chunk boundaries in `train.py`, so it changes reachability as well as distance. E1 B2-dense averages terminal and earlier BCE, whereas `cur_shared` adds a separately weighted earlier mean.
  **Fix.** Keep the terminal base and auxiliary budget fixed, compare one early vs one late checkpoint for distance, vary checkpoint count within reachability strata for density, verify evidence gradients, and retain exact E1 B2-dense as a reference.
- **D — Require a decision gap by construction.** Extend the fixed-hazard, silent-delay design in `env.py` to two regions, each with one independently uniform hazardous side. Observe each side before failure, then reveal an independent uniform region at decision time. Conditional left/right risks are exact 0 or 1. The history oracle always moves safely. A memoryless mover collides with probability 1/2. A policy given only exact marginal left/right risks collides with probability 1/4 when it always moves, because opposite-side configurations alias. With stop, both restricted policies must sacrifice coverage to reduce collisions. Marginal training alone need not erase region information.
  **Fix.** Verify these oracle gaps under a common collision–coverage rule and probe marginal-trained latents with the revealed region to test whether the head or representation causes failure.
- **D — Equalize query information.** Scalar marginal risks average across the latent query. A hindsight decoder given the revealed region gets a different prediction task. Its sampled region may also provide fewer labels than dense all-region supervision.
  **Fix.** At identical checkpoints give both heads the same region/action inputs and balanced query draws or the full counterfactual table, using exact risks conditional on the prefix and region. Keep terminal supervision, loss, weights and head architecture fixed. With no new hazard evidence after failure, these conditional targets coincide.

## Important

- **A — Positive decoding establishes accessibility.** C5's full-BPTT B2 own head reaches 0.00041 despite weak pooled linear decoding. Failed probes, including at W=10, leave optimization, finite sample size and untested decoders as explanations. `encode` exposes hidden output only, although recurrence also carries the cell state.
  **Fix.** Probe hidden output and joint hidden/cell state separately, fit time-specific or time-conditioned probes across the delay, and use group-disjoint validation, fresh probe-fit groups, restart/data-size curves and prefix-oracle/prior controls. Check excess BCE above oracle entropy and held-out MSE before interpreting a plateau.
- **B — The arm chain identifies local contrasts.** Shared→separate isolates sharing only with matched effective architecture and initialization. Current→future is redundant in hidden_near. In intermittent without context, the conditional expectation of terminal posterior given the prefix equals current risk, so the contrast changes label variance at fixed Bayes target. Suffix access changes predictive information and could bypass memory. BCE→MSE is isolated only at future + context.
  **Fix.** Keep the chain, omit the hidden_near duplicate, add a suffix-only control and current+suffix BCE to test target × context in intermittent, and add future-zero-context MSE only if claiming loss effects across contexts.
- **B/C — Scale, convergence and stress attribution.** C5 found ceiling λ selections and readout-dependent rankings. C also increases the number of averaged checkpoints with D, while H changes perception, recurrence and dynamics width together in `train.py`.
  **Fix.** Report fixed-scale and tuned contrasts with aux/base encoder gradient norms, extend boundary optima and training budgets, and run a fixed-count checkpoint sensitivity. Interpret H as joint width, reuse E1 as an anchor, and report paired seeds and uncertainty against prior/oracle and own-head/probe metrics.
- **Keep criterion.** E1 supports diagnostic follow-up and C5 confirms pairing's preregistered falsification. E1's decision rule barely separates strong arms. D's marginal-oracle gap demonstrates a query bottleneck. A remaining research limitation would be a reproducible decision gap for query-matched B2-dense and B4 under full BPTT despite converged training and an oracle that succeeds.
  **Fix.** Prespecify a collision–coverage gap and require it across seeds and stress settings before advancing a method claim.

## Minor

- **A/C — Cohort interpretation.** `eval.py` fixes retention cohorts by terminal posterior, which can select sides whose evidence arrives later in intermittent mode.
  **Fix.** Label the terminal cohort and pair it with all-side and current-posterior curves and cohort counts.
