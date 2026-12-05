#!/bin/bash
# Second F worker (same configs as run_sod_f.sh, tail of the list in reverse; skip-if-done avoids repeats).
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
{
for s in 2 1 0; do for m in f6_freeze f5s f5; do echo "F --method $m --phase2 cautious --tin suff --seed $s"; done; done
for s in 2 1 0; do for m in f6_update f5s f5 f4 f2; do echo "F --method $m --phase2 lowexp --seed $s"; done; done
} | PYTHONPATH= xargs -P 1 -L 1 python -W ignore -m pilot.hsdl.sod 2>&1 | grep -v "Adroit\|wandb:"
echo SOD_F2_DONE
