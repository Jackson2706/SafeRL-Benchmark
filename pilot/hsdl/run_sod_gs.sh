#!/bin/bash
# G student propagation: factorised teacher (cue+evidence inputs) distilled into the recurrent student, strict Phase II n=2000.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
until grep -q SOD_F_DONE exp/hsdl/sod_f.log; do sleep 30; done
for s in 0 1 2; do for v in complete severe; do for b in masked oracle_ipw em; do
  echo "F --method f6_freeze --phase2 strict --verify $v --belief $b --tin suff --ns 2000 --seed $s --out exp/hsdl/sod_gs"; done; done; done | \
  PYTHONPATH= xargs -P 3 -L 1 python -W ignore -m pilot.hsdl.sod 2>&1 | grep -v "Adroit\|wandb:"
echo SOD_GS_DONE
