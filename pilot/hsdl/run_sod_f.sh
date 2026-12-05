#!/bin/bash
# Experiment F: two-phase knowledge accumulation, D=20, H=32, full BPTT, seeds 0-2. Starts after G finishes.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
until grep -q SOD_G_DONE exp/hsdl/sod_g.log; do sleep 30; done
{
for s in 0 1 2; do for m in f2 f3 f3_obs f4 f5 f5s f6_freeze f6_update; do echo "F --method $m --phase2 cautious --seed $s"; done; done
for s in 0 1 2; do for m in oracle f2 f3 f3_obs f4 f5 f5s f6_freeze; do echo "F --method $m --phase2 strict --seed $s"; done; done
for s in 0 1 2; do for m in f2 f4 f5 f5s f6_update; do echo "F --method $m --phase2 lowexp --seed $s"; done; done
for s in 0 1 2; do for m in f5 f5s f6_freeze; do echo "F --method $m --phase2 cautious --tin suff --seed $s"; done; done
} | PYTHONPATH= xargs -P 2 -L 1 python -W ignore -m pilot.hsdl.sod 2>&1 | grep -v "Adroit\|wandb:"
echo SOD_F_DONE
