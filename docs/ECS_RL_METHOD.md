# Evidence-Constrained Compositional Safe RL

ECS-RL scores one-step behaviors with a DQN and separately bounds the probability of immediate binary physical failure. The six modules live under `algorithms/proposed/ecs_rl`.

| Module | File | Responsibility |
|---|---|---|
| M1 | `context.py` | Validate the policy observation and preserve jointly plausible hazard masks |
| M2 | `knowledge_bank.py` | Store versioned, deduplicated Bernoulli and censored counts |
| M3 | `retrieval.py` | Match behavior, region, severity, horizon, continuation, and evidence source |
| M4 | `compositional_inference.py` | Optimize risk over evidence and structural constraints |
| M5 | `decision.py` | Classify actions and debit the certified upper risk from the episode allowance |
| M6 | `acquisition.py` | Rank certified stationary experiments by expected reduction in the decision gap |
| Integration | `algorithm.py` | Reuse DQN, counted collection, task hooks, replay and checkpoints |

For each valid key, the count-indexed confidence allocation is α/[K n(n+1)], where K bounds the number of distinct keys. Hoeffding bounds apply when outcomes for a key have a stationary conditional Bernoulli mean and valid trial accounting. Censored outcomes contribute at the unfavorable endpoint for each bound. Training and task-local trial families each receive half of the configured confidence budget. The scope is the training bank plus one independent adaptation task. A simultaneous claim over many separately adapted tasks requires its own across-task allocation. Confidence α and failure allowance δ are separate quantities.

M4 assigns a variable in [0, 1] to each hazard cell. Evidence constrains the corresponding cell. A declared interaction prior constrains the signed Möbius sum of its subcells. The solver minimizes and maximizes across the jointly plausible masks with SciPy HiGHS and outward numerical padding. Box-only bounds are exact. Conflicts and uncertified solver outcomes are unresolved. For the mathematical fixture, exact lower-order cells leave ABC at [0, 1]. An independently supplied triple-coefficient bound [0, 0.20] narrows it to approximately [0.05, 0.25]. Both contain the decision threshold 0.10.

M5 spends upper conditional one-step probabilities from the remaining episode allowance. The resulting union bound is conditional on simultaneous confidence coverage, calibration of the stated structural assumptions, and valid context sets. The corridor supplies an independently justified protected route and a terminating abort. An abort is logged as a failed mission. Training and deployment both filter regular and epsilon-random actions. The point-estimate and additive ablations deliberately override the evidence interpretation and do not support general safety guarantees.

M6 uses a stationary assay with deterministic outcomes indicating risk bins [0, 0.08], [0.08, 0.18], and [0.18, 1]. Closed interval constraints conservatively represent boundary outcomes. A declared categorical predictive model ranks experiments by expected reduction in the difference between the best possibly safe and best certified task values. Only real counted assay outcomes enter task-local constraints. A no-probe task preserves unresolved outcomes. The assay calibration and zero risk while stationary are construction assumptions of this experiment. The implementation needs independently validated measurement error and protective-action models before use in another setting.

The environment changes only the ABC gate hazard across paired worlds. Training uses masks 0–6 with an explicit engineering envelope of [0, 0.05] for the gate crossing. The learner receives no exact gate risks, privileged labels, test-world identity, or simulator state. The external task supplies B as degradation of a telemetry channel while hazard-presence bits remain observed. The finite prototype uses one lane, discrete actions, and immediate outcomes. Multi-step evidence needs a versioned continuation, a failure event over the entire horizon, and independent or otherwise statistically controlled rollouts.

## ICML 2024 comparison

`algorithms/off_policy/runtime_composition.py` independently implements the extended goal-conditioned values described by Kevin Leahy, Makai Mann and Zachary Serlin in *Run-Time Task Composition with Safety Semantics*. Provenance is the ICML 2024 paper, Table 1, equations 2–4 and 17–20, and Appendix F. An official code repository, upstream revision, and source-code license could not be verified. Local source is covered by the repository license. [Paper](https://proceedings.mlr.press/v235/leahy24a.html)

Extended values have a separate head for each primitive and reachable labeled terminal goal. The learner uses undiscounted targets, terminal goal mismatch and no-termination penalties scaled by η³ and η⁴ respectively, and symbolic violation rewards. MV uses η-weighted step cost on restricted entry. PS uses an explicit prioritized negative primitive and an η² violation scale, with task formulas expressed in negation normal form. Conjunction and disjunction take pointwise min and max. RO/MV negation reflects across the universal and empty values. PS looks up a learned negative head. The combined avoidance variant trains a joint avoidance head, as motivated by Appendix F.

The deterministic labeled reference exercises shared-dynamics composition. The compositional hazard experiment changes actual dynamics across masks and adds an external Bernoulli failure event. The symbolic restricted-cell label is shared observation and differs from physical failure. Neural primitive learning uses shared replay and goal relabeling with a finite horizon. Exact finite-table checks and learned CPU smoke runs give separate evidence. The paper's deterministic shared-dynamics guarantees do not transfer to the stochastic held-out benchmark.
