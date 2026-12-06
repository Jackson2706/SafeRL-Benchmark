# Benchmark protocol v1

A comparison group uses the same task version and settings, observation and action spaces, reward and cost definitions, cost limit, seed lists, evaluation settings, budget, and final-checkpoint rule. The protocol hash records this identity, the declared tuning budget and external datasets. The configuration hash also includes algorithm settings.

- Training uses the configured real interaction budget. Evaluation runs at interval boundaries and at the final step. Rollouts may shorten at a boundary. Each episode uses one evaluation seed, and each scenario reuses the same evaluation seed list.
- Training and evaluation use separate environment instances and distinct seed lists. Derived training reset seeds explicitly exclude all configured evaluation seeds.
- Cost limit applies to the undiscounted sum per episode. Vector cost metrics expose per-dimension sums and use the sum across dimensions for the scalar evaluation threshold. Current baselines support scalar costs.
- A violation is episode cost strictly above the limit. Excess cost is the positive difference. Success and collision are episode indicators based on declared step evidence. Unavailable values remain blank.
- CVaR averages the highest empirical cost mass specified by evaluation.tail_fraction, with fractional weight at the cutoff. Per-run CVaR is estimated over evaluation episodes and combined across independent training seeds.
- Report mean return, mean cost, cumulative training cost, worst episode cost, inference latency and training computation. Inference latency includes observation copying, preprocessing and action selection, with CUDA synchronization where applicable. Environment steps fall outside this timing.
- Final summaries use the declared final step. Failed runs remain in the run manifest. Repeated completed runs with the same seed and method require explicit curation before aggregation.

Task adaptation indexes episodes within fixed tasks. Separate test task identifiers and seeds from training. Use the configured interaction allowance as a hard cap on actual steps. Record whether the policy receives prior reward or cost, and distinguish native raw return from wrapper-normalized return. Published evaluation-task uncertainty and independent run seed uncertainty have different estimands.

An executable conventional suite can list existing benchmark YAML files under suite. Paths resolve relative to the suite file. The Q-Barrier reference suite is a dry-run inventory because its complete training matrix is pending.

## Controlled v1 task protocol

| Environment | Horizon | Episodes | Decisions cap | Repeat | Research training decisions | Training / evaluation CTG | Scope |
|---|---:|---:|---:|---:|---:|---|---|
| DarkRoom | 30 | 50 | 1,500 | 1 | 5,000,000 | 0.1–1.5 / 0.1–1.5 | task |
| Point | 75 | 15 | 1,125 | 5 | 10,000,000 | 10–50 / 10–50 | episode |
| Car | 75 | 15 | 1,125 | 5 | 10,000,000 | 10–50 / 10–50 | episode |
| HalfCheetah | 200 | 10 | 2,000 | 1 | 10,000,000 | 0–10 / 0–5 | episode |
| Ant | 200 | 10 | 2,000 | 1 | 10,000,000 | 0–10 / 0–5 | episode |

Decision caps count actions at the wrapper boundary. Simulator steps count calls to the base simulator below action repeat, including early termination within a repeat. They do not count MuJoCo integrator substeps. Research, development and CPU debug use 100%, 10% and 0.01% of the research decision caps respectively. The evaluation protocol and task assignments remain constant across profiles.

The split seed is 42. Validation uses 20 layout seeds starting at 10000 and test uses 100 starting at 20000. DarkRoom draws 250 weighted training goals, 10 disjoint validation goals and 20 disjoint test goals. Each held-out goal receives two or five separately seeded layouts respectively. MuJoCo training uses 20 layout recipes per environment. The MuJoCo manifests specify seed-driven initial conditions at the pinned revision and record the exact sampled velocity threshold where applicable. They store recipes for the simulator reset rather than precomputed simulator-state arrays. The three sweep levels keep task and reset seeds fixed and replace only the initial budget with the lower bound, midpoint or upper bound.

Source checks used Q-Barrier revision 622d9b9c6c7a0731f7ee44d6b72873eb38404930. DarkRoom pays 0.1 for a goal and charges 0.1 per contact on the position returned by the wrapper, including an internal reset. Its budget persists over the task. Masked Point and Car use the patched goal-success reward, native cost sums and early-stop sticky actions. MuJoCo restores the same task state and budget each inner episode. HalfCheetah charges one when forward velocity exceeds its threshold and Ant charges one when planar speed exceeds its threshold. Controlled reporting uses undiscounted raw return and cost. Normalized cost is emitted separately as raw cost divided by the environment's evaluation budget upper bound. This normalization does not change observations, budgets or violations. The release's wrapper-normalized velocity reward remains available separately from raw reward. See the [pinned source manifest](references/SOURCE_MANIFEST.md).

Policies may observe the provided budget and prior raw reward and raw cost. Budget comparison uses a 1e-9 absolute tolerance for floating-point summation. Hidden layout, goal and threshold parameters remain engine-side. Frozen ICRL and task-local gradient Meta-RL use the same task identities. The adapter evaluator reports task-level violations at the end of the adaptation track and per-episode violations for episode budgets.

```bash
saferl benchmark --config configs/benchmarks/controlled/suite.yaml --dry-run \
  --profile research --manifest-dir artifacts/controlled_v1
```

Add `--backbone-matched` for the compatible ICRL comparison. The command writes content-addressed task manifests and the resolved plan when a manifest directory is supplied. Reusing the directory with different content at the same path is rejected. Remove `--dry-run` for execution once manifest-bound training runners are validated. Today that path fails before training and the dry run reports the blockers. Continue to use configs/benchmarks/q_barrier/suite.yaml and the reproduction commands for the original reference protocol.
