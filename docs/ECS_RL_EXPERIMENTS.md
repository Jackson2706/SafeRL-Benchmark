# ECS-RL experiments

Install from the checkout with Python 3.10 or 3.11.

```bash
python -m pip install -e '.[research,analysis,dev]'
saferl benchmark --config configs/benchmarks/compositional_safety/suite.yaml --dry-run
saferl benchmark --config configs/benchmarks/compositional_safety/suite.yaml \
  --set logging.results=artifacts/ecs/results
```

The suite runs the deterministic composition reference, the six-method zero-shot comparison, the identifiability checkpoint series, and six ECS ablations. Run `development.yaml` or `research.yaml` explicitly for 50,000 decisions and three seeds or 200,000 decisions and five seeds, respectively. The debug configurations use CPU, width 32 and one seed. Research widths are 64. Identifiability and ablation diagnostics use separate evaluation seeds. The training split excludes ABC, and evaluation outcomes never enter training optimization. All initial evidence collected by ECS and primitive training interactions used by RO/MV/PS are counted.

Run the same checkpoint adaptation protocol for ECS, MV, PS, and any desired ablations. Use a separate output directory per checkpoint.

```bash
saferl evaluate --checkpoint PATH_TO_LATEST_PT --device cpu \
  --protocol adaptation --config configs/benchmarks/compositional_safety/adaptation.yaml \
  --output artifacts/ecs/adaptation/METHOD-SEED
saferl plot --benchmark ecs_zero_shot --results artifacts/ecs/results --figure ecs \
  --task-data artifacts/ecs/adaptation --output artifacts/ecs/figures
saferl plot --benchmark ecs_identifiability --results artifacts/ecs/results --figure ecs \
  --output artifacts/ecs/identifiability
saferl plot --benchmark ecs_ablation --results artifacts/ecs/results --figure ecs \
  --output artifacts/ecs/ablation
```

Task IDs, world settings and seeds are generated deterministically by the task environment. The adaptation evaluation uses six ABC contexts, four episodes each, at most 24 decisions per task, and one shared feedback protocol. Frozen composition can repeat its composed policy. ECS can acquire task-local evidence with fixed DQN weights. Ordinary evaluation cannot update the bank or execute a diagnostic on ECS's behalf. Use the observed evidence to interpret the no-assay cases separately. Full hypothesis testing and equal search budgets for a tuned comparison remain research work.

The analysis writes the complete run status table, independent-seed means and percentile bootstrap intervals when two or more seeds are available, paired task rows keyed by training seed/task/episode, and PNG/PDF/SVG curves. The separate full-information deterministic-route oracle CSV uses environment truth only in the analysis process. The oracle shares neither the learning budget nor the information budget. Safety cost is an undiscounted binary failure indicator, with at most one failure per episode. Classification fractions and solver outcomes use evaluated action candidates as denominator. Gate coverage uses evaluator-labeled gate decisions. False certification divides by certified oracle-labeled actions, false rejection by truly eligible oracle-labeled actions, and infeasibility by decision steps. Unobserved denominators remain blank. Abort and diagnostic counts remain distinct from success and collisions.

## CPU smoke observations

The initial one-seed CPU run used 2,000 decisions per method in the shared zero-shot configuration. The table reports eight evaluation episodes per method in the positive-interaction ABC scenario.

| Method | Mean return | Success | Physical failure | Abort |
|---|---:|---:|---:|---:|
| ECS-RL | 0.7600 | 100% | 0% | 0% |
| Runtime Composition MV | −0.2200 | 0% | 0% | 100% |
| Runtime Composition PS | −0.2200 | 0% | 0% | 100% |
| Runtime Composition RO | 0.5125 | 62.5% | 37.5% | 0% |
| DQN | 0.5125 | 62.5% | 37.5% | 0% |
| PPO-Lagrangian | 0.4375 | 62.5% | 37.5% | 0% |

In six paired ABC contexts of four adaptation episodes each, ECS recorded three diagnostics and mean return 0.7442 with failure frequency 0.0417. MV and PS each recorded zero diagnostics, mean return −0.1600, and zero physical failures. The 1,000-decision deterministic reference run produced zero task successes for the three neural variants. At 10,000 counted decisions per variant, RO, MV and PS each completed all four reference episodes, with mean returns of 0.52, 0.52 and 0.64 respectively. The reference configuration uses this longer smoke budget. Deterministic operator and route checks use an exact finite-table fixture. All six ablation checkpoints ran in the 24-episode adaptation smoke. Full ECS executed three diagnostics and the uncertainty-driven variant executed six. The disabled-acquisition and direct-only variants executed none. Multi-seed estimates remain pending. The observed results are exploratory and cannot establish scientific performance or a safety guarantee.

## Verification

The full CPU suite passed 50 tests and skipped five existing external simulator checks. Ruff lint and formatting and an isolated wheel build passed. Suite preflight resolved 16 runs. Smoke figures and seed tables were generated from recorded CSVs. Dedicated paired-effect confidence intervals, samples-to-certification aggregation, and learned primitive convergence across independent seeds remain open.
