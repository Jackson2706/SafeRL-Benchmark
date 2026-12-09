# Reproducibility

A run has a unique directory under results/benchmark/environment/method/run_id. It contains config.yaml, metadata.json, train_metrics.csv, eval_metrics.csv, episode_metrics.csv, logs, checkpoints and summary.json. TensorBoard activation is optional. The evaluator uses an independent seeded RNG context and restores the standard Python, NumPy and Torch RNG states.

At each evaluation boundary, the runner writes metric rows and atomically replaces latest.pt. Resume restores model and optimizer state, replay, recurrent state, counters, and RNG. CSV rows past the saved boundary are discarded on resume. Work interrupted before the first boundary needs a new run. GridWorld restores complete environment state. Simulator adapters without state serialization start a fresh training episode and discard partial episode state. Checkpoints are trusted Python artifacts. Load only checkpoints from a trusted source.

The training checkpoint captures the configured experiment and resumes with the same settings. Environment or algorithm changes require a new run. A process lock prevents concurrent writers to the same run directory. Evaluation and checkpoint output timings can vary even when the policy trajectory is reproduced.

Records include installed dependency versions, the Git commit and dirty flag, hardware, start and end times, and the resolved configuration hash. For publication, retain the exact source revision and dependencies. CPU smoke tests do not establish cross-device bitwise reproducibility or published-result replication.

Optional lr_decay and lr_decay_steps apply a multiplicative schedule on each optimizer's own update clock. The optimizer and scheduler clocks are checkpointed together. The CLI handles keyboard interruption and termination signals by preserving the most recent completed evaluation boundary.

External reference checkpoints, author data and native run outputs carry separate provenance. The adapter preflight checks the checkout revision and the released Q-Barrier checkpoint digest before launching the author evaluator. Native offline outputs record the dataset checksum, training task IDs and update/sample counters. Exact offline continuation is pending.

## Interpreter profiles

The CPU CI profile installs the core pins from `pyproject.toml`: Gymnasium 0.28.1, filelock 3.17.0 and CPU PyTorch 2.6.0.

The simulator profile used for the recorded Safety-Gymnasium, MuJoCo and DarkRoom runs is the conda environment `bcsi`. `artifacts/ecs/resources.json` and the recorded pytest logs come from it. Its versions differ from the core pins:

| Package | `bcsi` (simulator profile) | `pyproject.toml` core pin |
|---|---|---|
| Python | 3.10 | 3.10–3.11 |
| torch | 2.6.0+cu124 | 2.6.0 |
| numpy | 1.23.5 | 1.23.5 |
| gymnasium | 0.29.1 | 0.28.1 |
| safety-gymnasium | 1.2.0, editable from the Q-Barrier `622d9b9` vendor | 1.0.0 (`environments` extra), 1.2.0 (`phase3-simulators` extra) |
| mujoco | 2.3.3 | 2.3.3 |
| omegaconf | 2.3.0 | 2.3.0 |
| filelock | 4.1.0 | 3.17.0 |

Activating `bcsi` sets three variables:

- `PYTHONPATH` is emptied, so a system ROS installation does not inject Python 3.12 packages or pytest plugins.
- `SAFERL_Q_BARRIER_CHECKOUT` points to the pinned Q-Barrier Git checkout outside this repository.
- `ECS_DARKROOM_SOURCE` points to that checkout's `envs/dark_room/envs/darkroom.py`, SHA-256 `b318573f…`.

With these set, the full suite runs without simulator skips:

```bash
conda activate bcsi
python -m pytest -q
```

The `fcsrl` conda environment is not a supported profile. It lacks the required `omegaconf` dependency and has torch 2.11.
