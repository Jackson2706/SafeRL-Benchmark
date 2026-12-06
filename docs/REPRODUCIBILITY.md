# Reproducibility

A run has a unique directory under results/benchmark/environment/method/run_id. It contains config.yaml, metadata.json, train_metrics.csv, eval_metrics.csv, episode_metrics.csv, logs, checkpoints and summary.json. TensorBoard activation is optional. The evaluator uses an independent seeded RNG context and restores the standard Python, NumPy and Torch RNG states.

At each evaluation boundary, the runner writes metric rows and atomically replaces latest.pt. Resume restores model and optimizer state, replay, recurrent state, counters, and RNG. CSV rows past the saved boundary are discarded on resume. Work interrupted before the first boundary needs a new run. GridWorld restores complete environment state. Simulator adapters without state serialization start a fresh training episode and discard partial episode state. Checkpoints are trusted Python artifacts. Load only checkpoints from a trusted source.

The training checkpoint captures the configured experiment and resumes with the same settings. Environment or algorithm changes require a new run. A process lock prevents concurrent writers to the same run directory. Evaluation and checkpoint output timings can vary even when the policy trajectory is reproduced.

Records include installed dependency versions, the Git commit and dirty flag, hardware, start and end times, and the resolved configuration hash. For publication, retain the exact source revision and dependencies. CPU smoke tests do not establish cross-device bitwise reproducibility or published-result replication.

Optional lr_decay and lr_decay_steps apply a multiplicative schedule on each optimizer's own update clock. The optimizer and scheduler clocks are checkpointed together. The CLI handles keyboard interruption and termination signals by preserving the most recent completed evaluation boundary.

External reference checkpoints, author data and native run outputs carry separate provenance. The adapter preflight checks the checkout revision and the released Q-Barrier checkpoint digest before launching the author evaluator. Native offline outputs record the dataset checksum, training task IDs and update/sample counters. Exact offline continuation is pending.
