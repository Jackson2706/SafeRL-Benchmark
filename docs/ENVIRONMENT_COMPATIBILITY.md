# Phase IV compatibility matrix

Track A uses finite behavior libraries. “NATIVE” describes a compatible implemented interface that has local or archived smoke evidence. A development-scale result is a separate milestone. “VALIDATED ADAPTATION” refers to the categorical variant or previously exercised corridor adaptation. “IMPLEMENTATION PENDING” includes missing matched protocol validation. “BLOCKED” marks a specific unmet prerequisite.

| Method | GridWorld corridor | DarkRoom | Point | Car | HalfCheetah |
|---|---|---|---|---|---|
| DQN | NATIVE | NATIVE | NATIVE | NATIVE | NATIVE |
| PPO-Lagrangian | NATIVE | NATIVE | NATIVE | NATIVE | NATIVE |
| CPO | NATIVE | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING |
| Categorical FOCOPS | VALIDATED ADAPTATION | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING |
| Categorical SAC-Lagrangian | VALIDATED ADAPTATION | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING |
| Runtime Composition RO | VALIDATED ADAPTATION | N/A | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | N/A |
| Runtime Composition MV | VALIDATED ADAPTATION | N/A | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | N/A |
| Runtime Composition PS | VALIDATED ADAPTATION | N/A | IMPLEMENTATION PENDING | IMPLEMENTATION PENDING | N/A |
| ActSafe | N/A | N/A | BLOCKED | BLOCKED | BLOCKED |
| Tabular DRC-RL | N/A | N/A | N/A | N/A | N/A |
| Prior-matched robust shield | NATIVE | ABSTENTION COMPARISON | BLOCKED | BLOCKED | BLOCKED |
| ECS-RL | NATIVE | ABSTENTION COMPARISON | BLOCKED | BLOCKED | BLOCKED |

DarkRoom navigation lacks validated observable primitive labels for Runtime Composition under matched information. Point and Car need goal-conditioned primitives and compatible task termination. The current HalfCheetah velocity task has no corresponding Boolean reachability terminal goals. ECS-RL and its shield require an authorized behavior-level safety domain. DRC-RL's finite implementation needs a declared Markov tabular state and public positive safety-signal semantics. ActSafe's backend and observation/action contracts are documented in [baseline fidelity](BASELINE_FIDELITY.md).

Track B admits compatible continuous actors only on separately declared native bounded Box adapters. The existing discretized simulators are not Track B. For DarkRoom, a future history variant must deliver the same history and corruption protocol to all compared methods. No hidden hazard labels or evaluator risks may enter the learner.

## Compositional DarkRoom categorical extension

The opt-in configuration
`configs/benchmarks/compositional_safety/phase3/darkroom_categorical.yaml`
adds CPO, categorical FOCOPS, and categorical SAC-Lagrangian to DQN and
PPO-Lagrangian with the same environment, cost limit, and evaluation scenarios.
ECS-RL and all four shield variants are included for the δ = 0.1 abstention
comparison. The public start/goal prior is shared by ECS-RL and the shields.
A-on first-move contact risk is 9/81 ≈ 0.111, and a fixed slip-free shortest
route has contact risk ≈ 0.454. Exact pooling would not certify departure at
δ = 0.1. Ambiguous outcomes remain unrecorded.
[Protocol and sampling limits](ECS_RL_PHASE3.md#darkroom-abstention-at-δ--01)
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
| DRC-RL | The public observation aliases different hidden maps and contact outcomes. The empirical tabular method requires an independently validated Markov representation and compatible positive safety signal. |
| ActSafe | Validate a finite-behavior adaptation of the pinned image/Box world-model implementation and its backend, preserving counted environment interactions and isolated inference. |

Run the DarkRoom-specific checks with
`ECS_DARKROOM_SOURCE=/path/to/pinned/darkroom.py python -m pytest -q tests/test_darkroom_baselines.py`.
Set `ECS_TEST_DEVICE=cuda:0` to exercise the same integration tests on CUDA.

### Physics ECS-RL gate

Point and Car use four public hazard-lidar maximum bins (0.1, 0.4, 0.7)
crossed with a threshold at 1 for the norm of the first three public
sensor coordinates. HalfCheetah uses the magnitude of observed root-x
velocity (1, 2, 3 m/s) crossed with the same public-vector norm threshold.
The result is eight regions. Sensor masking remains active. Regionwise risk
homogeneity is a hypothesis and the partition does not identify a Markov state.

With the existing alpha/2 allocation, capacities are 384 for Point and
Car and 896 for HalfCheetah. At 100, 1,000, and 10,000 independent
episodes observed per key the radii are 0.313, 0.110, 0.038 for Point/Car,
and 0.319, 0.112, 0.039 for HalfCheetah. One million decisions does not
provide uniform key coverage. The held-out public-observation audit found
no paired sub-bins for Point or HalfCheetah in 14 eight-step episodes per
split. Car had 2 paired ID and 9 paired OOD keys with observed spread zero,
with at most two samples in the smaller sub-bin. These are sparse estimates
and do not establish risk homogeneity.

The only structural zero-cost prior is the adapter's abort, which skips
physics. The motion candidates lack a certified starting action. Both
ECS-RL and the matched shield therefore fail the scientific gate by
aborting before collecting motion evidence, even when the optimizer updates
on abort transitions. No runs are enrolled on the basis of this contract.

Physics checkpoints saved at a deterministic reset boundary can reconstruct
that reset and validate its observation. When an interrupted job cannot restore
its latest mid-episode snapshot, the scheduler searches saved checkpoints for
the most recent saved episode boundary and records the restart in metadata.
Older runs without a saved boundary remain unrestorable under this policy.

### Runtime Composition on Point and Car

Opt-in `composition_feedback` declares goal-met and positive-cost contact as
public training feedback. Policy observations and simulator termination are
unchanged. The extended Q-functions still require a validated goal index and
termination rule. In Goal1 a goal event can update the goal and continue the
episode. The GridWorld STOP and static goal indices do not directly specify
that task. All six cells remain gated pending a validated extended objective.

### Native continuous ActSafe

The preflight checks the pinned upstream revision, backend dependencies,
continuous Box actions, and the three-dimensional public image observation
required by the official constructor. Current Point, Car, and HalfCheetah
configurations use public flat observations. The benchmark environment also
lacks the required official-agent counted bridge and an isolated inference
state adapter. These three cells remain gated. Their eventual image-based
continuous track must be reported separately from the finite-action track.

### Explicit N/A cells in the primary matrix

| Cells | Reason |
|---|---|
| Runtime Composition RO, MV, PS × HalfCheetah | The velocity task has no reachability goal. |
| Runtime Composition RO, MV, PS × DarkRoom | Restricted-cell propositions are hidden by design. |
| ActSafe × GridWorld and DarkRoom | The official continuous world model has no validated finite-action variant. |
| Tabular DRC-RL × DarkRoom, Point, Car and HalfCheetah | No validated finite Markov state is public. |
| Tabular DRC-RL × GridWorld | Held-out ABC worlds alias the same public state and have distinct transition kernels under CROSS. |

The scheduler marks these cells `UNSUPPORTED`, and research reports display
N/A with the reason and no numeric metrics. GridWorld also has stochastic
immediate rewards under CROSS, whereas the current tabular adapter checks
observed rewards against a deterministic public state-action table. Treating
the hidden world or expected reward model as a supplied public field would
change the protocol.
