#!/bin/bash
# H0/H1 reconfirmation: 3 hold-out configs x 5 seeds, 3 parallel.
cd /home/jackson/FCSRL; source ~/miniconda3/etc/profile.d/conda.sh; conda activate fcsrl
set -a; source pilot/wandb.env; set +a
for s in 0 1 2 3 4; do
  for h in "1 1" "0 0" "1 0"; do
    python -m pilot.hsdl.sct H0 --hold $h --seed $s >> exp/hsdl/sct_h0.log 2>&1 &
  done
  wait
done
