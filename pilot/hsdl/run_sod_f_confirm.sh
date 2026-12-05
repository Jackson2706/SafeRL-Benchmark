#!/bin/bash
# F confirmation: cue+evidence teachers; strict (0 violations) seeds 0-4 and cautious seeds 3-4 (5 seeds total).
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
until grep -q SOD_GS_DONE exp/hsdl/sod_gs.log; do sleep 30; done
{
for s in 0 1 2 3 4; do for m in f6_freeze f5s f5; do echo "F --method $m --phase2 strict --tin suff --seed $s"; done; done
for s in 3 4; do for m in f6_freeze f5s f5; do echo "F --method $m --phase2 cautious --tin suff --seed $s"; done; done
} | PYTHONPATH= xargs -P 3 -L 1 python -W ignore -m pilot.hsdl.sod 2>&1 | grep -v "Adroit\|wandb:"
echo SOD_FC_DONE
