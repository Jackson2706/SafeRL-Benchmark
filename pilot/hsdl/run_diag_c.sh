#!/bin/bash
# Diagnostic C: retention stress. B2, B2-dense, B4 (E1 configs, B4 lambda=10); D in {20,50,100}; H in {8,32};
# seeds 0-2; full BPTT. D=20,H=32 reuses E1 runs (exp/hsdl/e1). W&B stage "DiagC".
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
for s in 0 1 2; do for D in 20 50 100; do for H in 8 32; do
  [ "$D" = 20 ] && [ "$H" = 32 ] && continue
  echo "--method b2 --D $D --H $H --W 0 --seed $s --stage DiagC --out exp/hsdl/diag_c"
  echo "--method b2_dense --D $D --H $H --W 0 --seed $s --stage DiagC --out exp/hsdl/diag_c"
  echo "--method b4 --D $D --H $H --W 0 --lam 10 --seed $s --stage DiagC --out exp/hsdl/diag_c"
done; done; done | PYTHONPATH= xargs -P 2 -L 1 python -W ignore -m pilot.hsdl.train 2>&1 | grep -v "Adroit\|wandb:"
echo DIAG_C_DONE
