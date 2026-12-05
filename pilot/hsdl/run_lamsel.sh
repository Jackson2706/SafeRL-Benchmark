#!/bin/bash
# lambda selection on held-out seed 99 (never reported). Logged to W&B as stage "lambda-select".
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL
set -a; source pilot/wandb.env; set +a
for W in 0 10; do for m in b4 b4c hsdl hsdl_rp hsdl_b4; do for l in 0.3 1 3 10; do
  echo "--method $m --W $W --lam $l --seed 99 --stage lambda-select --out exp/hsdl/lamsel"
done; done; done | PYTHONPATH= xargs -P 3 -L 1 python -W ignore -m pilot.hsdl.train 2>&1 | grep -v "Adroit\|wandb:"
echo LAMSEL_DONE
