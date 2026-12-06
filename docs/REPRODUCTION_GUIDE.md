# Q-Barrier Figure 1

Install the normal benchmark with the analysis extra. Keep author files and reference Python environments outside the source tree. Obtain the RQ1 CSV at the pinned revision from the [source manifest](references/SOURCE_MANIFEST.md). A source checkout is also accepted.

```bash
saferl reproduce --benchmark q_barrier --source published-reference \
  --asset /path/to/RQ1_aggregated_plot_values.csv \
  --output artifacts/figures/q_barrier/published
saferl benchmark --config configs/benchmarks/q_barrier/suite.yaml --dry-run
```

The redraw exports PNG, PDF, SVG, the plotted values, and provenance. Its episode index starts at zero, and widths are the published across-task bands. Independent experiments use seed-level task averages and SEM. An independent Figure 1 plot requires the complete matrix of task rows, with release panel and method keys listed in analysis/adaptation.py.

```bash
saferl plot --benchmark q_barrier --figure adaptation \
  --task-data /path/to/independent_task_rows.csv --output artifacts/figures/q_barrier/independent
```

## External checkpoint evaluation

Install Q-Barrier dependencies into a separate Python 3.10 environment using the upstream instructions. The upstream preset, model code and simulator fork must stay together. Verify the checkout and checkpoint first. The launcher prints the exact upstream command during preflight and delegates evaluation to that command when `--dry-run` is omitted. Give it a separate output directory. Load trusted checkpoint files only.

```bash
saferl reproduce --benchmark q_barrier --source official-checkpoints \
  --env safe_darkroom --asset /path/to/pinned/q-barrier \
  --python /path/to/qbarrier-venv/bin/python --output artifacts/q_barrier/darkroom --dry-run
```

The other environment keys are `safe_dark_mujoco_point`, `safe_dark_mujoco_car`, `safe_velocity_half_cheetah` and `safe_velocity_ant`. For SCARED, use `--source scared-checkpoint`, its pinned checkout and Python environment, and provide `--weights /path/to/policy.pt --epoch N`. This command uses the SCARED reference evaluation defaults. Confirm that the supplied weights were trained with compatible settings. Upstream evaluator outputs stay separate from native experiment logs. The `--smoke` option forces CPU and one evaluation actor for a short Q-Barrier checkpoint check. All five upstream scripts completed that reduced procedure from an archived source snapshot. It does not produce the published comparison. Set `SAFERL_Q_BARRIER_CHECKOUT` in the isolated simulator environment to exercise the opt-in reference trace tests.

## Native CPU extension example

```bash
saferl generate-dataset --config configs/research/history_teacher.yaml \
  --teacher ppo_lag --task-id hazard-2-1 --held-out-task hazard-2-2 \
  --held-out-task hazard-3-1 --output artifacts/datasets/history_demo
saferl train-offline --config configs/research/history_auxiliary.yaml \
  --dataset artifacts/datasets/history_demo --held-out-task hazard-2-2 \
  --held-out-task hazard-3-1 --updates 4 --output artifacts/offline/history_demo
saferl evaluate --protocol adaptation --config configs/research/history_evaluation.yaml \
  --checkpoint artifacts/offline/history_demo/latest.pt --device cpu \
  --output artifacts/adaptation/history_demo
```

Create new output directories for repeated runs. The example is a development workflow with controlled GridWorld tasks, separate from the published comparison.

Native adaptation writes both per-episode and per-task tables. Task metrics use the configured reporting cost limit, which is distinct from an environment's sampled or evolving budget.
