#!/bin/bash
# Experiment E: supervision quality. 8 targets x 3 settings x 3 seeds (priority D=100,H=8).
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
for set in "100 8" "20 8" "100 32"; do set -- $set; for s in 0 1 2; do for t in oracle mc1 mc4 mc16 td teacher teacher_suff logged; do
  echo "E --target $t --D $1 --H $2 --seed $s"; done; done; done | \
  PYTHONPATH= xargs -P 2 -L 1 python -W ignore -m pilot.hsdl.sod 2>&1 | grep -v "Adroit\|wandb:"
echo SOD_E_DONE
