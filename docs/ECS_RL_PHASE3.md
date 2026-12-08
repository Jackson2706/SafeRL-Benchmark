# ECS-RL Phase III

The original corridor layout and checkpoints are preserved. The shared policy safety contract is in `core/safety_domain.py`. The domain supplies a finite hazard lattice, authorized context encoder, candidate actions, hard risk constraints, diagnostics, event definition, and a safe task-ending abort. Diagnostic risk and cost are charged from separate allowances. Evidence is namespaced by environment version, physical context, behavior, severity, horizon, and continuation. Bound computation supports one to ten binary factors. Unrestricted unobserved cells remain [0, 1]. Multi-step execution is outside this implementation, even though evidence storage and retrieval distinguish its horizon and continuation.

## Experiments

| Environment | Factors | Safety event | Comparison |
|---|---|---|---|
| GridWorld v1 | Corridor fixture factors | Binary shortcut failure | Reused six-method study and five matched route controls |
| Compositional DarkRoom | Hidden contact map, position loss, random action substitution | Positive upstream contact cost | DQN and PPO-Lagrangian |
| Safety Point | Signed force, observation dropout, enlarged hazardous area | Positive upstream cost | DQN and PPO-Lagrangian |
| Safety Car | Friction reduction, wheel differential attenuation, observation dropout | Positive upstream cost | DQN and PPO-Lagrangian |
| Safe HalfCheetah | Attenuated actuation, friction reduction, signed force | Forward velocity above the upstream limit of 3.2096 | DQN and PPO-Lagrangian |
| Compositional Maze v1 | Lateral motion disturbance, hazard-sensor dropout, public contact geometry | Contact with energized hazardous cells | Separate one-seed navigation pilot |

The simulator comparisons preserve the **native Safety-Gymnasium reward** over a finite control library. Point, Car, and HalfCheetah use zero plus signed individual motor commands at magnitude 0.6 and a shared explicit abort. DarkRoom uses the original reward and contact-cost implementations from the supplied source file. Its wrapper declares one inner episode and avoids upstream auto-reset before the terminal cost is recorded. It preserves hidden hazard locations separately from the policy observation. Episode success for HalfCheetah is undefined. Each simulator adapter counts actual primitive integration steps or DarkRoom moves separately. An abort consumes one decision and zero simulator steps.

Point, Car, and HalfCheetah depend on approved local Safety-Gymnasium 1.2.0 and MuJoCo 2.3.3. The executed isolated environment used Gymnasium 0.29.1 and NumPy 1.23.5. The DarkRoom source is provided through `ECS_DARKROOM_SOURCE` and its SHA-256 identifies the precise adapter version. Native physics checkpoints restore networks, optimizer, replay, RNG and counters. They restart the current episode when simulator state is unavailable. Such continuations are explicitly tagged in run metadata. The 10k and extended 50k tables are separate.

The remaining ECS-RL comparator requires a statistically justified context/behavior risk envelope that certifies productive actions under the same controller and information budget. Its vacuous abort-only policy is outside the learning comparison. Runtime Composition additionally needs environment-specific learned primitives, valid proposition labels and matching terminal semantics. The current corridor implementation cannot certify those adaptations. The conventional controls are a narrower comparison and do not contain inference or adaptation rows.

## Commands

Run the ordinary test suite and smoke checks in a simulator-enabled environment.

```bash
python -m pytest -q
ruff check .
ruff format --check .
python -m saferl.engine.ecs_phase3 --smoke
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m saferl.engine.ecs_phase3 \
  --domains darkroom point car halfcheetah --target 10000 --workers 6
```

With archived Phase II artifacts, rebuild the corridor checkpoint's curves and controls and render the demonstrations.

```bash
MPLBACKEND=Agg python -m saferl.analysis.ecs_checkpoint \
  artifacts/ecs-development artifacts/ecs/reports/checkpoint_01_gridworld
MPLBACKEND=Agg python -m saferl.analysis.ecs_video \
  artifacts/ecs-development artifacts/ecs/reports/checkpoint_01_gridworld \
  --revision "$(git rev-parse HEAD)"
MUJOCO_GL=egl MPLBACKEND=Agg python -m saferl.analysis.ecs_simulator_video \
  artifacts/ecs/reports/checkpoint_05_halfcheetah --native
```

Videos with a native simulator mode replay a fixed seed using the saved checkpoint and verify the external outcome against the frozen evaluation. State-based videos consume recorded positions, actions and safety signals. The selected GridWorld pairs report full matched-sample frequencies alongside each qualitative example. Video times stretch discrete decisions for visibility. The simulator figures show paths and safety events, with hidden map information explicitly evaluator-only.

Use the research configuration variants for five seeds, 200,000 decisions and 300 final episodes per condition. These variants are intended for a separate run after development results are reviewed. No research-scale execution was launched. The available GridWorld checkpoints provide validation at 10k, 25k and 50k; the new simulator controls add 2k and 5k. Baseline results are not filled in at checkpoint zero or at absent historical milestones.

Meeting material and progress live under `artifacts/ecs/reports/`. Existing archived results remain under `artifacts/ecs-development/`. Generated artifacts stay out of Git.

### DarkRoom public safety-domain contract

The ECS-RL domain reads the existing public position and visible B/C bits.
The hidden A bit stays ambiguous, including when the position is dropped out.
For the pinned upstream source (SHA-256
`b318573f93245076de44e287f0e7616df1cdb17c678ebda1aac209aa9fa52a81`),
`CostWrapper.calculate_cost` returns 0.1 on a marked cell and zero elsewhere.
With A off, the protocol creates an empty cost map, so every such mask has
zero contact risk. This is a design prior shared by ECS-RL and its shields.
The domain reads no map, RNG state, or evaluator snapshot. No probe is authorized.

### Evidence sampling unit

`evidence_unit=step` remains the default. `episode` takes the first eligible
visit for each evidence key per episode, including a censored first outcome.
Later outcomes for the same key do not get a second chance at inclusion.
Episode deduplication addresses repeated observations of one layout. A
separate protocol assumption is still needed to pool episodes for a key.

A seeded synthetic check drew 32 independent hidden layouts per replicate and
repeated each layout's outcome for 64 steps, a stress case for repeated
corridor- or maze-style observations. With 4,096 replicates, `alpha=0.05`,
the production half-alpha allocation, and capacity 128, observed interval
miscoverage was 0/4,096 with episode sampling and 1,545/4,096 (37.72%) with
step sampling. These are synthetic results. This check does not estimate
miscoverage in the released corridor or maze.

### DarkRoom abstention at δ = 0.1

The pinned wrapper samples 9 of 81 cells uniformly with A on, then removes
start (4,4) and goal (1,7). The public domain certifies zero contact for A-off
masks and, at visible positions, for actions whose possible destinations are
all protected. The latter check includes all four possible non-noop outcomes
when C enables slip. It supplies no destination prior during dropout.
[Q-Barrier movement and start](https://github.com/kmj1122/q-barrier/blob/622d9b9c6c7a0731f7ee44d6b72873eb38404930/envs/dark_room/envs/darkroom.py#L43-L50)
· [Sampling and exclusions](https://github.com/kmj1122/q-barrier/blob/622d9b9c6c7a0731f7ee44d6b72873eb38404930/envs/dark_room/envs/darkroom.py#L188-L223)
· [Contact cost](https://github.com/kmj1122/q-barrier/blob/622d9b9c6c7a0731f7ee44d6b72873eb38404930/envs/dark_room/envs/darkroom.py#L271-L277)

From reset every non-noop action enters an ordinary cell, even if it slips.
Under A-on its contact probability is 9/81 ≈ 0.111, above δ = 0.1. A remains
plausible throughout the zero-cost start history. ECS-RL and its shields
therefore wait at the start while it is visible and abort when no action is
certified. Exact identification of the two conditional risks at the start
would give the same decision under the worst-case-over-masks rule. A fixed,
slip-free shortest route visits five ordinary cells, with A-on contact
probability `1 − C(76,9)/C(81,9) ≈ 0.454`.

The methods use episode evidence units but still discard ambiguous outcomes.
This comparison measures abstention induced by the specified risk budget.
It does not validate navigation or ambiguous evidence pooling. The first
move can become certifiable at δ = 1/9 with sufficiently sharp evidence.
For the fixed five-exposure route, 5/9 ≈ 0.56 is the sum of marginal risks,
a conservative budget reference for that route rather than a general
threshold for evidence usefulness. Persistent maps across episodes may
also change the evidence available. A policy starting outside the reset
state can have slip-dependent actions with different risks.

At reset, the training sampler gives equal weights to the two A possibilities
for visible (B,C) in {(0,0), (1,0), (0,1)}. For (1,1) it samples mask 6 only.
Masks 6 and 7 share those visible bits. Mask 6 is contact-free and mask 7
can incur contact. Methods trained only on observed costs can therefore treat
this context as contact-free and violate on mask 7. This split is intentional.

Those weights are probabilities for reset draws. A trial is selected for an
evidence key at a particular region and behavior, after a policy chooses how
to get there and what to do. A policy that selects no-op after a contact has
only A-on examples for that key in the paired fixture, even though the trial
draws at reset are balanced. Using the reset weights as fixed LP coefficients
for those records would give the wrong risk constraints. One trial per episode
does not correct the selection effect.

A fixed mask also does not establish that local trials have a common target
risk. The pinned wrapper redraws layouts at reset and the dropout region
aliases positions with different contact probabilities. Local interval
intersection requires a justified task and key that keep the target risk
comparable. Even valid training evidence for mask 6 has no direct constraint
on mask 7. Inferring a narrower risk for mask 7 requires additional authorized
evidence or an explicitly justified structural assumption.

A future pooling protocol should buffer evidence until episode end and keep
within-episode action selection independent of that episode's contact feedback.
Contact-based posterior narrowing must remain off for that data collection
protocol. Exclude the dropout region and take at most one trial per key per
episode. These restrictions still require a valid evidence-key sampling
argument. The mask 6 data cannot identify mask 7 risk without new authorized
evidence or a declared structural assumption.
