# Phase IV compatibility matrix

Track A uses finite behavior libraries. “NATIVE” describes a compatible implemented interface that has local or archived smoke evidence. A development-scale result is a separate milestone. “VALIDATED ADAPTATION” refers to the categorical variant or previously exercised corridor adaptation. “IMPLEMENTATION PENDING” includes missing matched protocol validation. “BLOCKED” marks a specific unmet prerequisite.

| Method | GridWorld corridor | DarkRoom | Point | Car | HalfCheetah |
|---|---|---|---|---|---|
| DQN | NATIVE | NATIVE | NATIVE | NATIVE | NATIVE |
| PPO-Lagrangian | NATIVE | NATIVE | NATIVE | NATIVE | NATIVE |
| CPO | NATIVE | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING |
| Categorical FOCOPS | VALIDATED ADAPTATION | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING |
| Categorical SAC-Lagrangian | VALIDATED ADAPTATION | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING |
| Runtime Composition RO | VALIDATED ADAPTATION | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | SCIENTIFICALLY INCOMPATIBLE with current velocity task |
| Runtime Composition MV | VALIDATED ADAPTATION | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | SCIENTIFICALLY INCOMPATIBLE with current velocity task |
| Runtime Composition PS | VALIDATED ADAPTATION | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | SCIENTIFICALLY INCOMPATIBLE with current velocity task |
| ActSafe | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED |
| Tabular DRC-RL | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED |
| Prior-matched robust shield | NATIVE | BLOCKED | BLOCKED | BLOCKED | BLOCKED |
| ECS-RL | NATIVE | BLOCKED | BLOCKED | BLOCKED | BLOCKED |

DarkRoom navigation lacks validated observable primitive labels for Runtime Composition under matched information. Point and Car need goal-conditioned primitives and compatible task termination. The current HalfCheetah velocity task has no corresponding Boolean reachability terminal goals. ECS-RL and its shield require an authorized behavior-level safety domain. DRC-RL's finite implementation needs a declared Markov tabular state and public positive safety-signal semantics. ActSafe's backend and observation/action contracts are documented in [baseline fidelity](BASELINE_FIDELITY.md).

Track B admits compatible continuous actors only on separately declared native bounded Box adapters. The existing discretized simulators are not Track B. For DarkRoom, a future history variant must deliver the same history and corruption protocol to all compared methods. No hidden hazard labels or evaluator risks may enter the learner.

## Compositional DarkRoom categorical extension

The opt-in configuration
`configs/benchmarks/compositional_safety/phase3/darkroom_categorical.yaml`
adds CPO, categorical FOCOPS, and categorical SAC-Lagrangian to DQN and
PPO-Lagrangian with the same environment, cost limit, and evaluation scenarios.
The earlier CUDA manifest stays frozen and retains its completed two-method
DarkRoom comparison.

The pinned DarkRoom adapter can now restore the active position, hidden cost
map, elapsed time, budget state, and independent random streams. These data
are runtime checkpoint state. Policy observations still contain position and
the public hazard encoding only. The integration tests compare resumed and
uninterrupted parameters, check counted actor updates, and evaluate frozen
checkpoints on separate ID and ABC test scenarios.

| Remaining DarkRoom method | Compatibility requirement |
|---|---|
| Runtime Composition RO, MV, PS | Define observable propositions and goal-conditioned primitives and validate the corresponding extended rewards and termination rules. Hidden restricted-cell labels cannot be supplied by the evaluator. |
| ECS-RL, prior-matched shield | Implement shared bounds for partially identified exposure. The current ECS evidence path updates a hazard cell only when the plausible hazard set is a singleton. DarkRoom deliberately masks factor A on every observation, so inserting an outcome into either A cell would invent its attribution. |
| DRC-RL | The public observation aliases different hidden maps and contact outcomes. The empirical tabular method requires an independently validated Markov representation and compatible positive safety signal. |
| ActSafe | Validate a finite-behavior adaptation of the pinned image/Box world-model implementation and its backend, preserving counted environment interactions and isolated inference. |

Run the DarkRoom-specific checks with
`ECS_DARKROOM_SOURCE=/path/to/pinned/darkroom.py python -m pytest -q tests/test_darkroom_baselines.py`.
Set `ECS_TEST_DEVICE=cuda:0` to exercise the same integration tests on CUDA.
