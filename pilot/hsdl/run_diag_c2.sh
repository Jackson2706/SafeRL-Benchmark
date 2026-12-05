#!/bin/bash
# Diagnostic C2: why does B4 fail at H=8, D=100? Same lambda (10), BCE aux: future+context and current-risk sep head.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
for s in 0 1 2; do for m in sup_fut_ctx sup_cur_sep; do
  echo "--method $m --D 100 --H 8 --W 0 --lam 10 --seed $s --stage DiagC2 --out exp/hsdl/diag_c2"; done; done | \
  PYTHONPATH= xargs -P 3 -L 1 python -W ignore -m pilot.hsdl.train 2>&1 | grep -v "Adroit\|wandb:"
echo DIAG_C2_DONE
