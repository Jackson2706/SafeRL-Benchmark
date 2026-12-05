#!/bin/bash
# C14: H0 seeds 0-1 ran before the S_feat fold-table fix / S_fac_nodyn; archive and re-run them.
cd /home/jackson/FCSRL; while kill -0 1367894 2>/dev/null; do sleep 60; done
mkdir -p exp/hsdl/archive/sct_h0_s01_pre_C14
for s in 0 1; do for h in 11 00 10; do mv exp/hsdl/sct_h0/H0_hold${h}_s$s exp/hsdl/archive/sct_h0_s01_pre_C14/ 2>/dev/null; done; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate fcsrl; set -a; source pilot/wandb.env; set +a
for s in 0 1; do for h in "1 1" "0 0" "1 0"; do python -m pilot.hsdl.sct H0 --hold $h --seed $s >> exp/hsdl/sct_h0.log 2>&1 & done; wait; done
