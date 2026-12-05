#!/bin/bash
# Experiment G (teacher level): 7 verification conditions x 5 seeds, Phase II n=2000.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
for s in 0 1 2 3 4; do for c in complete mcar mild severe nocov mar policy; do echo "G --cond $c --seed $s"; done; done | \
  PYTHONPATH= xargs -P 1 -L 1 python -W ignore -m pilot.hsdl.sod 2>&1 | grep -v "Adroit\|wandb:"
echo SOD_G_DONE
