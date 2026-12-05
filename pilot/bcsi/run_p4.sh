#!/bin/bash
# P4: 5 seeds x emission noise {1.0, 1.6}; CPU only
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL
for sig in 1.0 1.6; do for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES= python -m pilot.bcsi.p4 --seed $s --sig $sig > /dev/null 2>&1; echo done $sig $s; done; done
