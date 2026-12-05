#!/bin/bash
# E sensitivity: same as E but student early stopping on own labels (--es), outcome-label targets, H=8.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
for D in 100 20; do for s in 0 1 2; do for t in mc1 mc16 logged; do echo "E --target $t --D $D --H 8 --seed $s --es"; done; done; done | \
  PYTHONPATH= xargs -P 1 -L 1 python -W ignore -m pilot.hsdl.sod 2>&1 | grep -v "Adroit\|wandb:"
echo SOD_E_ES_DONE
