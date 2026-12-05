# Run guide (for later — nothing here has been executed)

## 0. Environments

```bash
bash scripts/setup_envs.sh          # ONE conda env `bcsi` for everything + writable copies in work/
conda activate bcsi; export PYTHONPATH=$PWD
```

### Unified environment (one env, one set-up for every method)

| Component | Version in `bcsi` | Upstream pin it overrides |
|---|---|---|
| Python | 3.10 | Ni 3.11; FCSRL 3.8 |
| torch | 2.6.0 + cu124 | Q-Barrier 2.10.0; Ni 2.11.0 (SCARED 2.6.0 kept) |
| flash-attn | 2.7.4.post1 | (SCARED's pin) |
| numpy | 1.23.5 | SCARED 2.2.6; Ni 2.4.3 |
| MuJoCo | 2.3.3 | SCARED 3.1.6; Ni 3.6.0 |
| gymnasium | 0.29.1 | Q-Barrier 0.29.0; Ni 1.2.3 |
| safety-gymnasium | Q-Barrier vendored `622d9b9`, non-editable | SCARED `bfa1c945` (absent locally) |
| cvxpy / cvxpylayers | 1.5.3 / 0.1.6 | Ni 1.8.2 / 1.0.4 |

- **Same simulator for all methods.** Every method uses the same safety-gymnasium build and the same MuJoCo build, so benchmark differences cannot come from simulator versions.
- **Overrides are deviations.** Each override is a deviation from that upstream's own pins and must be checked at runtime validation. Deviations from SCARED's own install are recorded in run manifests.
- **The only per-process difference is `amago`.** SCARED and Q-Barrier each ship a modified `amago` (13 files differ) and a top-level `envs` package. Neither is installed; each launch puts its own repo's `amago` on `PYTHONPATH`. One process therefore uses one upstream only.
- **Read-only sources.** `third_party/` and the FCSRL root are never written: code runs from `work/` copies, and `PYTHONDONTWRITEBYTECODE=1` is set in the env.

## 1. Inspect before running (static; safe)

```bash
python scripts/validate_configs.py --strict
python scripts/bcsi_run.py --config configs/experiments/I_weak_alignment.yaml            # dry run: plan only
python scripts/bcsi_run.py --config configs/experiments/L_benchmark_matrix.yaml --print-config
python scripts/run_baseline.py --method B4_SCARED --env SafetyPointGoal --seed 0 --out runs/b4   # prints argv
```

## 2. Tests (first runtime step)

```bash
PYTHONPATH=. $PY -m pytest -q tests -m "not integration"
PYTHONPATH=. $PY -m pytest -q tests -m integration          # needs MuJoCo + upstream venv
```

## 3. Analytical / synthetic (CPU)

```bash
for c in H_synthetic I_weak_alignment I_weak_alignment_M6 J_evidence_sufficiency J_verification_bias; do
  for s in 0 1 2 3 4; do $PY scripts/bcsi_run.py --config configs/experiments/$c.yaml --execute seeds.root=$s \
     output_dir=runs/$c/s$s; done; done
```

## 4. Track B (Phase I knowledge acquisition + Phase II frozen-context updates are one run)

```bash
$PY scripts/bcsi_run.py --config configs/experiments/H_trackB_darkroom.yaml --execute seeds.root=0
$PY scripts/bcsi_run.py --config configs/experiments/H_trackB_darkroom_factorial.yaml --execute
$PY scripts/bcsi_run.py --config configs/ablations/A2_no_bridges.yaml --execute
$PY scripts/bcsi_run.py --config configs/experiments/K_pointgoal.yaml --execute      # one robot / setting per process
```

## 5. Baselines

```bash
# Track A, official code (same `bcsi` env, run from the work/ copy)
python scripts/run_baseline.py --method B5_QBarrier --env SafetyCarGoal --seed 0 --out runs/b5 --execute
# Track B, evidence-matched
python scripts/run_baseline.py --method B5_QBarrier-EvidenceMatched --env BCSI-SafetyPointGoal \
    --evidence-config configs/environments/bcsi_pointgoal.yaml --seed 0 --out runs/b5em --execute
# B1/B2 (one split per process)
$PY scripts/upstream/run_safe_meta.py --algo SafeMeta --env SafetyPointGoal --split train -- --seed 0
# B6
python scripts/upstream/run_fcsrl_po.py --env SafetyPointGoal --evidence --seed 0
```

## 6. Benchmark matrix, aggregation, figures

```bash
$PY scripts/bcsi_run.py --config configs/experiments/L_benchmark_matrix.yaml --execute   # skips blocked cells
python scripts/aggregate.py --run-dirs "runs/I_weak_alignment/s*" --kind I --out results/I_summary.json
python scripts/make_figures.py --summary results/I_summary.json --kind I --out figures/I
```

W&B: the in-process runners (H–K) never log to W&B. For Experiment L, `--allow-wandb` only stops the runner from forcing `WANDB_MODE=disabled` on child processes; upstream launchers pass `use_wandb=false` unless built with `wandb=True`. The key comes only from `pilot/wandb.env` (never printed).
