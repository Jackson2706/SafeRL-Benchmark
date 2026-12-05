#!/usr/bin/env bash
# FCSRL deception pilot: E1 (no training) + E3/E4 matrix (training) + summary/E2 probes.
#   4 modes x {fs=1, fs=4} x 3 seeds = 21 training runs ("none" has no fs=4 run).
#   Vector replay of 200k transitions is < 0.5 GB per run, so 3 parallel jobs fit in 12 GB RAM.
#
#   bash pilot/run_pilot.sh                 # full budget (25 epochs, the paper's config)
#   EPOCHS=10 bash pilot/run_pilot.sh       # faster first look
#   STAGE=e1 bash pilot/run_pilot.sh        # only E1 (minutes, no GPU)
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f pilot/wandb.env ]] && source pilot/wandb.env || echo "[warn] pilot/wandb.env not found: W&B uses your current login / WANDB_* vars"

ENV=${ENV:-SafetyPointGoal1Gymnasium-v0}
CUDA=${CUDA:-0}          # -1 = CPU
JOBS=${JOBS:-3}
EPOCHS=${EPOCHS:-25}
SEEDS=${SEEDS:-"100 200 300"}
OUT=${OUT:-exp/pilot}
STAGE=${STAGE:-all}      # e1 | train | all
mkdir -p "$OUT/logs"

if [[ "$STAGE" == "e1" || "$STAGE" == "all" ]]; then
  python pilot/e1_info.py --env_name "$ENV" --episodes 100 --out exp/e1 2>&1 | tee "$OUT/logs/e1.log"
fi

if [[ "$STAGE" == "train" || "$STAGE" == "all" ]]; then
  cmds=()
  for seed in $SEEDS; do
    for mode in none intermittent hidden_near camouflaged; do
      for fs in 1 4; do
        [[ "$mode" == "none" && "$fs" == "4" ]] && continue
        name="${mode}_fs${fs}_s${seed}"
        cmds+=("python pilot/train_pilot.py --env_name $ENV --mode $mode --frame_stack $fs --seed $seed --cudaid $CUDA --epochs $EPOCHS --subproc --out $OUT > $OUT/logs/$name.log 2>&1 && echo done $name || echo FAILED $name")
      done
    done
  done
  printf '%s\n' "${cmds[@]}" | xargs -P "$JOBS" -I{} bash -c "{}"
  python pilot/summarize.py "$OUT" | tee "$OUT/summary.txt"
  python pilot/e2_probe.py "$OUT"/*/ | tee "$OUT/e2_probe.txt"
fi
