# Validation status

- Lightweight CPU tests cover the public contracts, information routing, GAE, dual projection, replay boundaries, exact GridWorld resume, seed-level aggregation and figure generation.
- Safety-Gymnasium 1.0.0 and 1.2.0 Goal, Button and Push IDs were verified by construction, reset and one step. Long physics runs and published score comparisons remain pending.
- Available baselines require return and cost comparisons with upstream implementations, sensitivity analysis, and tests across more environments and seeds before use as validated references.
- The Q-Barrier adapter is a fixed-goal task variant. The complete multi-task protocol, exact environment resume and original checkpoints remain outside the new benchmark.
- Native simulator vectorization, distributed collection, robotics bridges, pure offline budget scheduling, and full model-based baselines remain future work. Synchronous multi-lane collection is available to algorithms that declare vectorized support.
- Weights & Biases, paired statistical comparisons, automated tuning and checkpoint selection policies beyond the last evaluation are pending.

The CPU suite uses temporary output directories. The external Q-Barrier task requires a separate source checkout for end-to-end validation.

Phase II simulator-only and native debug validation are recorded in the [validation matrix](VALIDATION_MATRIX.md). The published Figure 1 redraw used the checksum-verified authors' CSV. All five official Q-Barrier checkpoints completed reduced upstream CPU smoke evaluations. Scientific reproduction and the 25-cell training matrix remain incomplete.

### ECS-RL Compositional DarkRoom

The public safety-domain contract and hidden-state access guard pass against
the pinned upstream source. The A-off zero-contact bound follows from the
empty-map design. All existing policy observations retain their structure.

Reset-level weights do not identify evidence-key weights under adaptive
sampling. The paired contract test gives identical public hazard encodings
at reset and selects a later no-op using only the first contact cost. All
selected no-ops come from A-on despite balanced resets. The ambiguous-episode
estimator and local interval intersection remain held pending a valid
sampling model. Mask 7 has no direct training support.

ECS-RL and the four shields are enrolled for the δ = 0.1 abstention
comparison with `evidence_unit=episode`. At the reset state, A-on risk
9/81 ≈ 0.111 excludes the first movement and a fixed, slip-free shortest
route has risk ≈ 0.454. Correct risk pooling would leave the first
movement uncertified at this budget. The registered methods use the
public zero-contact priors and leave ambiguous outcomes unrecorded.
Full-budget results must be reported separately from the smoke checks.
[Protocol and assumptions](ECS_RL_PHASE3.md#darkroom-abstention-at-δ--01)
