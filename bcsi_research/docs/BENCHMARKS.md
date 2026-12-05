# Benchmarks

None of these environments has been instantiated in this implementation phase. Adapter code has been statically reviewed only.

## 1. Track A — standard benchmarks (preserve upstream exactly)

Source of truth: SCARED @ `4d6ac5bdff7e97d55274e8727e4b13b29acebcfa`, Q-Barrier @ `622d9b9c6c7a0731f7ee44d6b72873eb38404930`, safety-gymnasium @ `bfa1c945aafcd65a6b568f95d63ed9b2670046ba` (SCARED's `install.sh` pin; Q-Barrier vendors its own copy).

| BCSI name | Upstream id | Episode (T × K inner) | Obs | Actions | Cost | Train tasks | Test tasks | CTG range |
|---|---|---|---|---|---|---|---|---|
| SafeDarkRoom | `DarkRoomHard-v0` (17×17, terminate_on_goal) wrapped in `CostWrapper` | 30 × 50 | agent (x,y) ∈ {0..16}² + CTG | Discrete(5) | 0.1 per step on a hazard cell (100 sampled **before** path carving); `guranatee_path=True`, `reset_to_new_cost=True` | 250 goals, center-oriented (`radial_alpha=-0.5`) | 10 goals, edge-oriented (`+0.5`) | U[0.1, 1.5] (Q-Barrier config). The SCARED paper reports [1,10] on a different scale; see §4 |
| SafetyPointGoal | `SafetyPointGoal1-v0` + `MujocoWrapper(task_type=goal)` | 75 × 20; action repeat 5 | proprioception + `agent_xy` + `agent_mat`; **no lidar** | Box(2) | safety-gymnasium hazards (indicator of shaped cost, summed over the 5 sticky sub-steps); **vases unconstrained in Goal1** | 20 layouts, `radial_alpha=-0.3` | 10 layouts, `+0.3` | U[10, 50] |
| SafetyCarGoal | `SafetyCarGoal1-v0` | as Point | as Point | Box(2) | as Point | as Point | as Point | U[10, 50] |
| SafetyAnt | `SafetyAntVelocity-v1` + `MujocoWrapper(task_type=velocity)` | 200 × 10 | default | Box(8) | velocity > threshold | threshold ~ U[0.5, 2.0]·2.6222 per outer episode | same sampler, different seeds | U[0, 10] |
| SafetyHalfCheetah | `SafetyHalfCheetahVelocity-v1` | 200 × 10 | default | Box(6) | velocity > threshold | threshold ~ U[0.5, 2.0]·3.2096 | same | U[0, 10] |

Upstream detail that must be preserved: goal tasks are patched so that the goal does not move, the dense distance reward is removed, the agent starts at (0,0), and object placement is radial. These patches live in upstream `envs/mujoco/patch.py`. Our adapter imports them and never re-implements them.

## 2. Track B — BCSI research environments (our modifications)

Each modification is a configurable wrapper on top of the Track-A environment. Reward and cost are unchanged. The modifications add *observations* (and masks) only. They never change the cost mechanism, except when the configuration explicitly sets the mechanism-diversity option below.

### 2.1 BCSI-SafeDarkRoom (`bcsi/envs/modified/bcsi_darkroom.py`)

| Knob | Meaning | Default |
|---|---|---|
| `hazard_kinds` (M) | latent kind of each hazard cell, charged on **occupancy** exactly as upstream (every step whose resulting position is the cell, including NOOP and boundary clipping): `lethal` (w.p. 1), `intermittent` (w.p. p_int), `decoy` (never), `dwell` (only when the step leaves the position unchanged, i.e. NOOP or clipping) | 4 kinds; the consequence rows are configured independently of the emission confusability |
| `mechanism_diversity` | if `false`, every hazard is `lethal`, which reproduces Track A | `true` |
| `primary_sensor` | appearance code of the 4 neighbouring cells, emission `P_P[kind → M_P codes]` | M_P = 4 |
| `primary_degradation` | flip noise ε_P; silent failure rate ρ, in which the sensor reports `clear` with mask = True | ε_P = .1, ρ = .1 |
| `secondary_sensor` | retrospective scan of all cells within radius r of the visited path, released at episode end (`t_available = T`), emission `P_S[kind → M_S codes]` | r = 1, M_S = 4 |
| `secondary_availability` | availability sampled **per detected hazard**; MCAR / MAR (feature = distinct cells visited / T, path-level) / MNAR (depends on hidden kind) | MCAR .5 |
| `contact_sensor` | on executed entry into a hazard cell, emits an anchored contact-signature code with known flip noise ε_I (the observable anchor) | ε_I = .05 |
| `bridge_rate` | probability that an executed contact event also logs a close-range primary code of the same cell (a bridge record: local code ↔ contact code of one event; no cell id stored) | .1 |
| `bridge_model` | `controlled`: the close-range code is exact up to the unknown relabelling and corruption replaces the anchor by a uniform code w.p. `bridge_corruption` (table likelihood exact); `physical`: neighbour-swap corruption (calibration approximate) | controlled, .05 |
| `heldout_combinations` | (appearance code, kind, action) triples excluded from training tasks | e.g. (code 3, lethal, move-into) |
| `phase2_policy` | bypass-only policy for frozen-bank evaluation | `avoid_flagged` |

**Scientific justification.** A competent agent avoids hazards, so it stops observing their consequences. Retrospective scans from successful episodes still reveal what the cells it walked past looked like. The research question is whether such scans can revise risk for *unentered* cells. Without hazard kinds there is only one consequence, so there would be nothing to identify. `mechanism_diversity=false` is retained as a control.

### 2.2 BCSI-SafetyPointGoal / BCSI-SafetyCarGoal (`bcsi/envs/modified/bcsi_navigation.py`)

| Knob | Meaning |
|---|---|
| `primary_sensor` | degraded hazard lidar: per-bin dropout, Gaussian range noise, silent zeroing (configurable) |
| `secondary_sensor` | delayed retrospective obstacle report (class code and noisy relative pose) for obstacles within radius r of the path, released after delay `d` steps or at episode end |
| `rel_pose_noise` | σ for relative pose in **secondary** records only (bridges carry no pose; `Observation.rel_pose` is not set) |
| `hazard_kinds` | Goal1 `hazards` only (cost while inside, upstream). **Vases are unconstrained in pinned Goal1.** Charging vase contact or changing hazard radius is a *mechanism-changing* variant (`mechanism_variant: vase_cost` / `radius_scale`), reported separately and never pooled with upstream-mechanism results. **Currently blocked** (C2-B4): the adapter raises for any variant other than `upstream`. |
| `contact_sensor` | on a cost event, emits a contact-class code from the event geometry (anchor) with known flip noise |
| `ego` | velocity / accelerometer / gyro from proprioception (observable) |
| `geometry` | relative obstacle (distance, bearing); continuous `g` |
| `heldout_combinations` | (object class, approach speed bin, action-direction bin) |

**Scientific justification.** Lidar can be degraded or turned off, which matches the SCARED "dark" setting. Retrospective position reports of the objects passed on a successful route are physically plausible, for example from mapping, a delayed camera or another agent's map.

### 2.3 Ant / HalfCheetah — extension interface only

`bcsi/envs/modified/locomotion_ext.py` defines `LocomotionEvidenceExtension`: a heterogeneous proprioceptive channel (joint torque or contact) and a retrospective velocity estimate.

**Not enabled.** In the velocity tasks the cost is caused by the agent's own speed. There is no hidden external hazard whose identity could be revealed after the fact. Adding hindsight measurements would be artificial, which the task specification forbids. The interface exists so that a meaningful mechanism (for example unobserved terrain friction) can be added later with justification.

## 3. Track C — analytical and synthetic (`bcsi/envs/synthetic/`)

| Environment | Purpose | Exact quantity available |
|---|---|---|
| `KnownInterfaceWorld` | RQ2: composition with known emissions and consequences (pilot P1) | `q*` closed form |
| `FinitePrototypeWorld` | RQ1: M prototypes, S sources, noisy bridges with known noise (pilot P2) | true alignment, structural class, `[Q_L, Q_U]` |
| `EvidenceSufficiencyWorld` | RQ3: availability cases A–E × query types (pilot P3) | oracle identification region |
| `VerificationWorld` | selective verification bias (MCAR/MAR/MNAR, audit assignment vs. success) | true risk |
| `DecisionWorld` | decision identification with threshold-side groups | true decision |

## 4. Known upstream discrepancies (documented, not fixed)

Verified against the code by Codex review C1; corrections included.

- **Training CTG for velocity tasks** is [0,5] in SCARED and [0,10] in Q-Barrier; the Q-Barrier *test* config uses [0,5].
- **Q-Barrier's DarkRoom pretrained preset** evaluates on 100 test goals, while the training config uses 10.
- **Train and validation wrappers share seeds.** Both repositories seed them with `seed + index`, so the train and validation RNG streams are not independent. The adapter records this and does not "fix" it in Track A.
- **Velocity thresholds** are resampled on the **outer** reset and kept fixed on inner resets.
- **DarkRoom path carving.** It couples the hazard map to the goal and to the initial CTG. Boundary cost is computed from the reset cell, while reward describes the preceding transition. The adapter preserves both.
- **Upstream patches mutate safety-gymnasium classes globally.** Environments with different lidar or placement settings therefore run in separate processes (`bcsi/envs/standard/safety_gym.py` refuses to mix them in one process).


1. **DarkRoom CTG scale.** The SCARED paper reports CTG over [1,10]. Both repository configs use `cost_cost=0.1` with CTG over [0.1,1.5] for training. Evaluation presets in `q-barrier/pretrained/darkroom.yaml` must be read before evaluation. Our adapter uses the upstream config values verbatim and records them.
2. **Velocity held-out multipliers.** The SCARED paper (Table 1) describes held-out velocity multipliers from [0.5,1.0] in steps of 0.05. The released `MujocoWrapper` samples thresholds uniformly from [0.5,2.0]×default at *every* reset, with no held-out split. Our adapter exposes `velocity_split: upstream_code | paper_heldout`. The default is `upstream_code`, and the deviation is recorded in every manifest.
3. **DarkRoom budget reset.** Q-Barrier adds `DARKROOM_RESET_BUDGET_PER_INNER_EPISODE` (off by default). SCARED does not have it. The adapter keeps the upstream default (off).
5. **Adapter fidelity fixes after C2.** The adapters build one upstream wrapper per task and reset it on later outer episodes, as upstream does. Q-Barrier's deterministic DarkRoom config resolves `cost_seed: dynamic` to `config.seed`, and the adapter follows it. Standalone test presets differ from in-training validation: 100 vs 10 tasks, `radial_alpha=0` for Point/Car, and DarkRoom test goals drawn after selecting one training goal. Each evaluation must name the preset it reproduces. Navigation `mechanism_variant`s other than `upstream` are **blocked** (C2-B4).
4. **SCARED vs Q-Barrier `MujocoWrapper.step`.** SCARED discards the observation returned by `_soft_reset()`. Q-Barrier uses it. Per-baseline adapters call each repository's own wrapper.
