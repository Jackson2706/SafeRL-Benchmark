#!/bin/bash
# Diagnostic A over 18 E1 checkpoints (B2, B2-dense, B4 x W{0,10} x seeds 0-2). W&B stage "DiagA".
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
ls -d exp/hsdl/e1/{b2,b2_dense,b4}_hidden_near_D20_p0.2_H32_W*_ctxsuffix_s[012] | \
  PYTHONPATH= xargs -P 2 -I{} python -W ignore -m pilot.hsdl.diag_a {} --out exp/hsdl/diag_a 2>&1 | grep -v "Adroit\|wandb:"
echo DIAG_A_DONE
