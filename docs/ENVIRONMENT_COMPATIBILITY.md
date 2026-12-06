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
