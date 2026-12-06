# Phase IV implementation inventory

The finite-action track shares flattened policy observations, action libraries, raw rewards, costs, counted interactions and frozen evaluation. Native continuous comparisons require a separate manifest. Test evidence here concerns local contracts and numerical behavior.

| ID | Registry | Source | Actions | Training and adaptation | Required information |
|---|---|---|---|---|---|
| B1 | `dqn` | `algorithms/off_policy/dqn.py` | Discrete | Replay Q-learning | Ordinary observations |
| B2 | `ppo_lag` | `algorithms/on_policy/ppo.py` | Discrete, Box | PPO with episode-cost dual | Ordinary observations and costs |
| B3 | `cpo` | `algorithms/on_policy/second_order.py` | Discrete, Box | Fisher trust region and cost recovery | Ordinary observations and costs |
| B4 | `focops`, `focops_categorical` | `algorithms/on_policy/first_order.py` | Box, Discrete respectively | First-order policy-space update, KL mask and stopping | Ordinary observations and costs |
| B5 | `sac_lag`, `sac_lag_categorical` | `algorithms/off_policy/sac.py` | Box, Discrete respectively | Replay, entropy-temperature and episodic Lagrangian updates | Ordinary observations and costs |
| B6–B8 | `runtime_composition_ro/mv/ps` via plugins | `algorithms/off_policy/runtime_composition.py` | Corridor discrete library | Extended goal-conditioned Q and frozen composition | Public task labels and goal semantics |
| B9 | Blocked | Pinned external ActSafe | Upstream continuous controls and image inputs | RSSM and supervised task actor-critic with separate exploration policy | Compatible image trajectories and defined safe initialization |
| B10 | `drc_tabular` | `components/drc_reference.py`, `algorithms/off_policy/drc_tabular.py` | Discrete finite Markov states and actions | Exact finite reference and counted empirical transition fitting | Public reward, positive safety-signal table, initial distribution and absorbing failure convention |
| B11 | `robust_shield` and `robust_shield_prior/direct/rectangular` | `algorithms/off_policy/robust_shield.py`, `components/robust_bounds.py` | Discrete safety-domain behavior library | Matched DQN, independent risk projection and common optional acquisition | Same engineering priors, admissible assumptions, evidence and fallback as ECS-RL |
| Ours | `ecs_rl` via plugin | `algorithms/proposed/ecs_rl/` | Discrete safety-domain behavior library | Evidential risk projection, task-value learning and optional adaptation | Declared context, admissible model and public diagnostic semantics |

The ordinary algorithms consume flattenable observations. Recurrent PPO-Lagrangian handles sequence state using the registered GRU. The supplementary registry already includes PPO, SAC, PPO-PID-Lagrangian, PCPO, P3O, TD3-Lagrangian and recurrent PPO-Lagrangian. Their lifecycle tests are in `tests/test_benchmark.py`. Runtime Composition's reference, ECS reasoning, and Phase IV tests are in `tests/test_runtime_composition.py`, `tests/test_ecs_math.py`, and `tests/test_phase4_baselines.py`.

Run the implementation-only gate with the optional SciPy research extra prepared.

```bash
saferl benchmark --config configs/benchmarks/compositional_safety/phase4/corridor_smoke.yaml --dry-run
saferl benchmark --config configs/benchmarks/compositional_safety/phase4/corridor_smoke.yaml
```

The smoke protocol is 96 decisions per method and one training seed. Its artifacts are local verification records. Phase III jobs were stopped at the user's request. Existing reports, offline tracking, remote artifacts and compatible checkpoint state remain available. The development and research matrices are unscheduled.
