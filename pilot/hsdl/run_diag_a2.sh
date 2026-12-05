#!/bin/bash
# Diagnostic A2 (fresh-data probes + cross-time transfer) on the 18 Diagnostic-A checkpoints. Local only (no new training).
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL
ls -d exp/hsdl/e1/{b2,b2_dense,b4}_hidden_near_D20_p0.2_H32_W*_ctxsuffix_s[012] | \
  PYTHONPATH= xargs -P 1 -I{} python -W ignore -m pilot.hsdl.diag_a2 {} --out exp/hsdl/diag_a2 2>&1 | grep -v "Adroit"
echo DIAG_A2_DONE
