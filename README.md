# SafeRL-Benchmark

SafeRL-Benchmark provides a shared experiment runtime for comparing reinforcement learning methods under explicit safety, information and evaluation protocols.

```mermaid
flowchart LR
    Config[Benchmark YAML] --> Registry[Plugin registries]
    Registry --> Trainer[Trainer]
    Trainer --> Collector[Counted training runtime]
    Collector --> TrainEnv[Training environment]
    Trainer --> Agent[Algorithm]
    Trainer --> Evaluator
    Evaluator --> EvalEnv[Evaluation environment]
    Evaluator --> Agent
    Trainer --> Artifacts[Metrics and checkpoints]
    Artifacts --> Analysis[Seed-level analysis]
```

The source modules live at the repository root. Installing the project exposes them under the `saferl` Python namespace.

## Install

Use Python 3.10 for the simulator extra. The core supports Python 3.10–3.11.

```bash
# For a CPU-only PyTorch installation, optionally run:
# python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[analysis,dev]'
# Optional
python -m pip install -e '.[environments,logging]'
```

## Run

```bash
saferl train --algorithm ppo_lag --env gridworld --seed 0 --set training.steps=128
saferl benchmark --config configs/benchmarks/gridworld.yaml
saferl evaluate --checkpoint results/<benchmark>/<env>/<method>/<run>/checkpoints/latest.pt
saferl train --resume results/<benchmark>/<env>/<method>/<run>/checkpoints/latest.pt
saferl aggregate --benchmark gridworld_debug
saferl plot --benchmark gridworld_debug
```

Run `saferl benchmark --config configs/benchmarks/safety_navigation.yaml` with the environment extra for the Safety Point Goal benchmark. Use repeated `--set key=value` overrides. The grouped example at `configs/benchmarks/ppo_gridworld.yaml` composes algorithm, environment, network, training, evaluation and logging settings.

## Coverage

- PPO and PPO-Lagrangian accept discrete and bounded continuous actions. DQN accepts discrete actions. SAC, SAC-Lagrangian and TD3-Lagrangian accept bounded continuous actions.
- GRU PPO and GRU PPO-Lagrangian support recurrent state. PPO PID-Lagrangian exposes a configurable PID multiplier.
- CPO, PCPO, FOCOPS and P3O provide trust-region, policy-space and penalty-based constrained optimization.
- GridWorld supports hidden hazards, observations with noise or dropout, history stacking, delayed costs and continuous or discrete actions. Gymnasium and Safety-Gymnasium adapters preserve the upstream action space. The optional fixed-goal Q-Barrier DarkRoom adapter accepts a source file from a separate Q-Barrier checkout.
- Baseline encoders flatten Gymnasium spaces. Research plugins can use CNN and multimodal components. Native vectorized simulator adapters, robotics and automatic hyperparameter tuning are outside current coverage.

## Extend

Create a Python class that implements `BaseAlgorithm` or extends a compatible baseline. Register the class through a YAML `plugin: module:ClassName` field, and use the normal benchmark command. The [auxiliary objective tutorial](docs/NEW_METHOD_TUTORIAL.md) shows a working extension and ablation.

See the [architecture](docs/ARCHITECTURE.md), [benchmark protocol](docs/BENCHMARK_PROTOCOL.md), [baseline references](docs/BASELINE_REFERENCES.md), [reproducibility guide](docs/REPRODUCIBILITY.md), and [validation status](docs/VALIDATION_STATUS.md) for scientific assumptions and remaining work.

## Hardware selection

Training and checkpoint evaluation default to `auto`. With a CUDA-enabled PyTorch build, the benchmark selects a visible NVIDIA GPU by compute capability, then total device memory. Otherwise it uses the CPU. This is a hardware heuristic. Small runs can be faster on the CPU, and simulator stepping runs on the CPU.

Use `--set training.device=cpu` or `--set training.device=cuda:0` to pin training. Use `saferl evaluate --device cpu --checkpoint PATH` to pin evaluation. The run records the selected training device, and resuming a new checkpoint reuses that device.

## Phase II and the Q-Barrier comparison

Redraw the authors' Figure 1 directly from their pinned, checksum-verified table.

```bash
saferl reproduce --benchmark q_barrier --source published-reference \
  --download --output artifacts/figures/q_barrier/published
saferl benchmark --config configs/benchmarks/q_barrier/suite.yaml --dry-run
```

The [reproduction guide](docs/REPRODUCTION_GUIDE.md) covers a local CSV, isolated Q-Barrier and SCARED checkpoint launchers, and the CPU teacher/offline/adaptation example. The [validation matrix](docs/VALIDATION_MATRIX.md) tracks the 25 combinations and identifies missing baseline implementations and assets.

## Shared controlled comparisons

```bash
saferl benchmark --config configs/benchmarks/controlled/suite.yaml --dry-run \
  --profile research --manifest-dir artifacts/controlled_v1
```

The [controlled protocol](docs/BENCHMARK_PROTOCOL.md#controlled-v1-task-protocol) specifies the shared tasks, budgets and seed schedule. The dry run resolves all 25 pairs and reports execution blockers. Use `--profile debug` or `--profile development` to reduce the planned training allowance, or `--backbone-matched` for compatible ICRL methods.

### Compositional safe RL

The ECS-RL research package studies safety under unseen combinations of observed hazards.
The benchmark includes learned RO, MV and PS runtime task composition, DQN and PPO-Lagrangian.
Install the `research` extra for the finite HiGHS inference backend.

```bash
saferl benchmark --config configs/benchmarks/compositional_safety/suite.yaml --dry-run
```

See [ECS-RL method](docs/ECS_RL_METHOD.md) and [experiment commands](docs/ECS_RL_EXPERIMENTS.md).

The [Phase II development protocol](docs/ECS_RL_DEVELOPMENT.md) runs staged checkpoints on three seeds, reserves a separate final test manifest, and exports the study figures and optional W&B records.

The [Phase IV baseline inventory](docs/BASELINE_IMPLEMENTATIONS.md) lists registry identifiers and the implementation smoke protocol. See the [fidelity checks](docs/BASELINE_FIDELITY.md) and [environment compatibility matrix](docs/ENVIRONMENT_COMPATIBILITY.md) before configuring a research comparison.
