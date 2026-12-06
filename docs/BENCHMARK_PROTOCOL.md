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
