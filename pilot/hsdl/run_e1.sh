#!/bin/bash
# E1: hidden_near, D=20, p=0.2, H=32; full BPTT (W=0, primary) and W=10 (ablation); seeds 0-2.
# + ctx=zero arm for b4/hsdl (full BPTT) + normal-mode control for b2/b4/hsdl (full BPTT).
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL
set -a; source pilot/wandb.env; set +a
LAM=$(PYTHONPATH= python pilot/hsdl/select_lam.py exp/hsdl/lamsel); echo "lambda: $LAM"
echo "$LAM" > exp/hsdl/e1_lambda.json
lam() { PYTHONPATH= python -c "import json;print(json.loads('$LAM').get('$1_W$2',1.0))"; }
{
for s in 0 1 2; do
  for W in 0 10; do for m in b1 b2 b3 b2_dense b4 b4c hsdl hsdl_rp hsdl_b4; do
    echo "--method $m --W $W --lam $(lam $m $W) --seed $s --stage E1 --out exp/hsdl/e1"; done; done
  for m in b4 hsdl; do echo "--method $m --W 0 --lam $(lam $m 0) --ctx zero --seed $s --stage E1 --out exp/hsdl/e1"; done
  for m in b2 b4 hsdl; do echo "--method $m --W 0 --lam $(lam $m 0) --mode normal --seed $s --stage E1 --out exp/hsdl/e1"; done
done
} | PYTHONPATH= xargs -P 3 -L 1 python -W ignore -m pilot.hsdl.train 2>&1 | grep -v "Adroit\|wandb:"
echo E1_DONE
