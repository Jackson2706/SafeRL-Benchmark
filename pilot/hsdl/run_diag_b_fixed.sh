#!/bin/bash
# Diagnostic B fixed-lambda check (after Codex C8 blocker): matched supervision weights, seeds 0-2, W=10.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
{
for s in 0 1 2; do
  for l in 1 10; do for m in sup_cur_shared sup_cur_sep sup_cur_ctx sup_fut sup_fut_ctx; do
    echo "--method $m --mode intermittent --W 10 --lam $l --seed $s --stage DiagB-fixed-lambda --out exp/hsdl/diag_b/fixed"; done; done
  for ck in all early late; do
    echo "--method sup_cur_sep --mode hidden_near --ck $ck --W 10 --lam 3 --seed $s --stage DiagB-fixed-lambda --out exp/hsdl/diag_b/fixed"; done
done
} | PYTHONPATH= xargs -P 1 -L 1 python -W ignore -m pilot.hsdl.train 2>&1 | grep -v "Adroit\|wandb:"
echo DIAG_B_FIXED_DONE
