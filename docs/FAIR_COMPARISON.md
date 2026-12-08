# Fair comparison

Use identical benchmark task and evaluation settings across methods. Declare a comparable tuning budget and reserve evaluation scenarios for reporting. The configuration records tuning and dataset declarations. Review those declarations alongside the code and data provenance.

Performance comparisons permit algorithm-specific hyperparameters. Controlled comparisons can declare common hidden layer widths in network.hidden, one evidence policy and matched scenario settings. Width matching alone gives no guarantee of parameter-count or architecture equivalence. Check trainable parameter counts and document recurrent and auxiliary-head differences.

Use independent training seeds as the sampling units. Seed-level bootstrap intervals are pointwise and unpaired. Curves show available seed counts and the manifest lists excluded failures. Censoring can bias apparent comparisons when failures correlate with performance. Avoid tuning against the reported curves or reporting the best seed.

Evaluation shift overrides may alter observation corruption. Matching exposed spaces and task descriptions is checked automatically. Review a plugin's implementation to verify that its descriptions capture all semantics relevant to the comparison.

Phase II reproduction uses the author-released aggregates or explicitly identified external checkpoints. Native controlled rows carry an adaptation protocol hash and an independent training seed. The figure builder rejects mixed provenance, incompatible protocols, missing episodes and inconsistent task sets.

## Controlled v1

The suite uses one protocol under configs/protocols/controlled_v1.yaml. Build a shared comparison by composing this file with a profile, an environment file and method files. Add a method by pointing the suite's algorithms list at its YAML. Learning rates, architecture and optimizer options belong there. Suite and command-line overrides cannot change shared fields. The optional matched backbone applies only to compatible ICRL methods, currently SCARED and Q-Barrier. It uses embedding/hidden width 64, four Transformer layers, eight attention heads and world-model width 256.

The research design uses training seeds 0–4. Tune with eight trials, seeds 0 and 1 and 10% of the research decision budget per run. Use the shared validation manifest. Validate again at 10%, 25%, 50% and 100% of the selected profile's training budget. Open the test split only for final evaluation. Independent task manifests are kept separate from the released checkpoint and published-data reproduction paths.

Controlled result aggregation requires independently trained runs and the resolved plan. A completed run must supply structured binding and accounting evidence. The aggregator shows failed, missing and incomplete runs in the coverage table. Formal means and paired comparisons require all five planned seeds and all task/episode rows per case. It averages episodes within task and tasks within seed, then bootstraps seeds for 95% intervals. Paired differences match both training seed and evaluation task ID before averaging. With five seeds, interpret the finite-sample interval accordingly.

```bash
saferl aggregate --benchmark controlled_v1 \
  --controlled-plan artifacts/controlled_v1/resolved-research-native.json \
  --run-manifest /path/to/runs.csv --task-data /path/to/final_tasks.csv
```

The run CSV fields are environment, method, train_seed, source, configuration_hash and status. Completed rows also provide JSON binding and accounting columns. Use controlled.controlled_binding to inspect the fields the runner must attest and engine.controlled_accounting.ControlledAccounting for counter names. Final task rows carry environment, method, train_seed, source, comparison_hash, task_id, episode, raw_return and raw_cost. Analyze each budget sweep level separately and retain its identity in the study outputs.

Native learner integrations can call engine.task_runner.evaluate_controlled_manifest with the resolved case, immutable manifest and observed run binding. It selects only the phase-authorized tasks and reuses the existing task evaluator. It does not supply the missing counted training runners.

### Phase IV comparison rules

Use [the implementation inventory](BASELINE_IMPLEMENTATIONS.md), [fidelity checks](BASELINE_FIDELITY.md) and [compatibility matrix](ENVIRONMENT_COMPATIBILITY.md) together. Keep finite behavior libraries and native continuous actuators in separate tracks. Expected episodic cost, one-step failure risk, symbolic safety propositions and a lower bound on positive robust safety signals are different constraints. Report the method's constraint alongside common external measurements. Select thresholds and ambiguity settings on validation tasks, with comparable tuning budgets.

Use the joint robust shield as the matched mechanism control for projection. Both procedures consume the same authorized constraints and evidence. A difference in certificate is a numerical or implementation discrepancy until demonstrated otherwise. Prior-only and rectangular variants test declared restrictions. Match diagnostic selection policies for projection-only tests. In acquisition tests, match diagnostics, predictive models and counted collection budgets, then vary the acquisition objective explicitly. The archived one-assay result cannot identify probe ranking quality.

CMDP baselines use a bound on expected episode cost. ECS-RL instead targets a
per-episode failure probability at most δ, with confidence at least 1−α under its
stated evidence and inference assumptions. ECS-RL spends the episode allowance on
certified one-step decisions. ECS-RL and the shields share a declared safety domain
containing design priors. The CMDP baselines receive the benchmark observations
and feedback without that domain. Disclose this information difference in comparisons.

Report violation rate, cost CVaR and worst-case cost alongside mean cost, with common
event definitions and the CVaR tail probability recorded in the analysis.
