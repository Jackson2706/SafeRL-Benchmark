#!/bin/bash
# python -m pilot.bcsi.p1b for seeds 0-4 (screening = 0-2, confirmation = 0-4)
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL
for s in 0 1 2 3 4; do [ -f exp/bcsi/pilot/p1b/s$s.json ] || python -m pilot.bcsi.p1b --seed $s; done
RECOMPUTE_TRAINLAW=1 python -m pilot.bcsi.p1b
