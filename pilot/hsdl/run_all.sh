#!/bin/bash
# lambda selection (seed 99) -> lock lambda -> E1 (seeds 0-2). All runs logged to W&B.
cd /home/jackson/FCSRL
bash pilot/hsdl/run_lamsel.sh > exp/hsdl/lamsel/run.log 2>&1
bash pilot/hsdl/run_e1.sh > exp/hsdl/e1_run.log 2>&1
echo ALL_DONE >> exp/hsdl/e1_run.log
