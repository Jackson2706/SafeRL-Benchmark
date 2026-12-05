#!/bin/bash
# usage: run_sct_queue.sh JOBFILE PARALLEL LOG.  Each line = arguments of `python -m pilot.hsdl.sct MW`.
cd /home/jackson/FCSRL; source ~/miniconda3/etc/profile.d/conda.sh; conda activate fcsrl
set -a; source pilot/wandb.env; set +a
cat "$1" | xargs -P "$2" -I{} sh -c "python -m pilot.hsdl.sct MW {} >> $3 2>&1"
