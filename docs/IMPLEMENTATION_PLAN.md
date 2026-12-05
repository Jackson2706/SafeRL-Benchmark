# Implementation plan

SafeRL-Benchmark is a standalone package. Earlier research projects are maintained in their own repositories.

1. Define contracts, plugin registration, typed configuration and protocol validation.
2. Add controlled navigation and simulator adapters with separate information channels.
3. Implement shared networks, trajectory storage and constraint utilities.
4. Implement PPO, DQN, SAC and their requested Lagrangian variants.
5. Implement extended baselines where mathematical fidelity and verification are feasible.
6. Run experiments with accounted interaction, separate evaluation, checkpointing and metadata.
7. Aggregate independent seeds and export figures and tables.
8. Demonstrate a configuration-registered auxiliary objective.
9. Run CPU checks and document implementation and validation status.

The core contracts, controlled GridWorld, Gymnasium adapters, reusable components and Priority 0 algorithms are implemented. Extended work currently includes GRU PPO variants and a PID multiplier. CPU verification follows engine integration.

The experiment engine, analysis, CLI and auxiliary example are implemented. Evaluation boundaries cap collection exactly. Each checkpoint commits one fully evaluated boundary. Tests exercise the first CPU workflows before simulator or scientific validation.

## Phase status

| Phase | Delivered |
|---|---|
| 1. Foundation | Installable package, contracts, plugin registration, structured YAML and grouped config composition |
| 2. Environments | GridWorld, Gymnasium and Safety-Gymnasium adapters, fixed-goal Q-Barrier adapter, information routing |
| 3. Components | Network building blocks, replay and sequence storage, GAE, Lagrangian/PID and trust-region utilities |
| 4. Priority 0 | PPO, SAC, DQN, PPO-Lagrangian and SAC-Lagrangian |
| 5. Priority 1 | CPO, PCPO, FOCOPS, P3O, PPO PID-Lagrangian, TD3-Lagrangian and both recurrent PPO variants |
| 6. Engine | Budgeted training, isolated evaluation, logging, checkpoint/resume and run metadata |
| 7. Analysis | Seed-level aggregates, learning curves, trade-off plots, sample efficiency and export |
| 8. Research | Configuration-registered auxiliary objective and controlled ablation |
| 9. Quality | CPU tests, GitHub workflow, attribution, user guides and validation status |

Scientific validation and the integrations listed in VALIDATION_STATUS.md remain pending.
