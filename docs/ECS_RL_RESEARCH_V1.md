# ECS-RL research-v1 campaign

The campaign freezes a five-environment candidate matrix with 12 primary methods, six independent-training ablation slots, and training seeds 0–4. The scheduler records every slot. Blocked entries carry explicit compatibility reasons and receive no metrics. Eligible runs restart at zero under this protocol. Historical development runs remain separate.

| Domain | Decisions per seed | Initial and periodic validation | Frozen scenarios |
|---|---:|---|---|
| GridWorld corridor mechanism reference | 200,000 | 0 and every 10,000 | ID and additive, positive, and negative ABC |
| DarkRoom | 500,000 | 0 and every 25,000 | ID and ABC |
| Point, Car, HalfCheetah | 1,000,000 | 0 and every 50,000 | ID and ABC |

Validation scenario seeds 44000–44013 and final scenario seeds 51000–51299 are disjoint from training seeds. Every final condition uses 300 episodes per policy. Physics and DarkRoom ID conditions cycle through the seven lower-order masks as evenly as possible. Evaluation is frozen and separate from training accounting. Hyperparameters are frozen from the existing implementations and compatible protocol settings. No held-out tuning is used.

The corridor is a mechanism comparison because its public protected route explains the archived ABC return. A1–A3 are independently trained. A4–A6 remain blocked as research-scale probe-ranking comparisons in the single-assay corridor. The larger maze still lacks validated learned navigation and cannot replace the reference as primary scientific evidence. Current simulator runs admit DQN and PPO-Lagrangian. The unvalidated compatible-control pairs and missing safety-domain contracts are tracked distinctly from completed comparisons. The two illustrative studies use generated finite model instances and archived paired structural trials. They do not contribute to trained policy seed counts.

Each checkpoint writes local curves, a versioned manifest and a stable tracking key. On resume, a saved exact simulator state is required. A backend without exact restoration can complete uninterrupted, while an interrupted run retains its checkpoint and failure record. Finalized evaluation and uploaded results are kept separate from completed environment report/video gates. Raw returns stay on their environment scales.

Controlled comparisons should interpret expected episodic costs, one-step failure risk and symbolic propositions as distinct. Unsupported cost and certification metrics stay unavailable. Checkpoint curves report actual cumulative interaction and safety counters, conditional evaluation summaries, and recorded wall time. Status receipts identify whether cloud tracking was verified. The uploader sends resolved configuration, allowed metric CSVs, frozen task manifests, source metadata and the final checkpoint. Existing SafetyRL is the verified project. Workspace plots can group by environment, method and protocol, and use counted interactions as their metric axis.

## Reproduction

```bash
export ECS_DARKROOM_SOURCE=/path/to/pinned/darkroom.py
export WANDB_ENTITY=jackson2706
export WANDB_PROJECT=SafetyRL
python -m saferl.engine.ecs_research --prepare
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
    python -m saferl.engine.ecs_research --workers 5
```

The launch on the current workspace uses an unattended user service named `saferl-ecs-research-v1.service`. Check its state with `systemctl --user is-active saferl-ecs-research-v1.service`. The process is bounded by frozen budgets with five single-threaded workers. Progress, manifest, report links and online receipts live in `artifacts/ecs/research/`. Run the same command against the same root for a checkpoint-aware continuation. A change to the scientific protocol needs a separate research root. Higher-budget extensions, new safety and diagnostic domain contracts, and missing benchmark-specific baseline validation require another verified protocol rather than selective extension after examining final tests.

## Blocker audit and corridor checkpoint

Refresh the read-only campaign inventory with
`python -m saferl.analysis.ecs_research_audit`. It reads a snapshot of the master
manifest and writes separate per-slot and grouped CSV files plus
`CAMPAIGN_INVENTORY.md`. It leaves scheduler state and run identities intact.

The interim five-seed corridor checkpoint is in
`artifacts/ecs/research/reports/gridworld_interim/`. Rebuild its seed statistics,
training curves, CPO critic audit and protected-route control with
`python -m saferl.analysis.ecs_corridor_research` after frozen test outputs exist.
The protected controller is one deterministic policy evaluated on the matched
scenario list. Its replicated rows do not represent independent training seeds.

CPO, categorical FOCOPS and categorical SAC-Lagrangian constructed successfully
and returned legal actions on all four non-corridor finite-action adapters.
These adapters currently return no serialized environment state. Exact
mid-episode recovery remains unverified for all twelve pairs, in addition to
pair-specific update and fairness validation. See
`artifacts/ecs/research/priority_compatibility.csv`. The active scheduler snapshots
the run queue on startup, so edits to the plan would not add work to that
process. New admissions require a verified handoff to a scheduler that can pick
up the added jobs without restarting the current workers.
