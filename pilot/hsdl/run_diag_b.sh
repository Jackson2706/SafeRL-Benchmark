#!/bin/bash
# Diagnostic B: supervision mechanism isolation. lambda in {1,3,10,30,100} selected on seed 99 by
# MLP-probe mse_haz per (arm, mode, W, ck); then seeds 0-2. W&B stages "DiagB-lambda-select" / "DiagB".
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
OUT=exp/hsdl/diag_b; mkdir -p $OUT
ARMS="hidden_near:sup_cur_shared:all hidden_near:sup_cur_sep:all hidden_near:sup_fut_ctx:all hidden_near:sup_cur_sep:early hidden_near:sup_cur_sep:late
intermittent:sup_cur_shared:all intermittent:sup_cur_sep:all intermittent:sup_fut:all intermittent:sup_fut_ctx:all intermittent:sup_cur_ctx:all intermittent:sup_fut_ctxonly:all"
for a in $ARMS; do IFS=: read mo m ck <<< "$a"; for W in 0 10; do for l in 1 3 10 30 100; do
  echo "--method $m --mode $mo --ck $ck --W $W --lam $l --seed 99 --stage DiagB-lambda-select --out $OUT/lamsel"
done; done; done | PYTHONPATH= xargs -P 2 -L 1 python -W ignore -m pilot.hsdl.train 2>&1 | grep -v "Adroit\|wandb:"
PYTHONPATH= python - <<'PY' > $OUT/lambda.json
import glob, json
best = {}
for f in glob.glob("exp/hsdl/diag_b/lamsel/*/metrics.json"):
    r = json.load(open(f)); c = r["config"]; k = f"{c['method']}|{c['mode']}|{c['W']}|{c['ck']}"; v = r["mlp"]["mse_haz"]
    if k not in best or v < best[k][1]: best[k] = (c["lam"], v)
print(json.dumps({k: v[0] for k, v in best.items()}))
PY
echo "lambda: $(cat $OUT/lambda.json)"
{
for s in 0 1 2; do for W in 0 10; do
  for a in $ARMS; do IFS=: read mo m ck <<< "$a"
    l=$(PYTHONPATH= python -c "import json;print(json.load(open('$OUT/lambda.json'))['$m|$mo|$W|$ck'])")
    echo "--method $m --mode $mo --ck $ck --W $W --lam $l --seed $s --stage DiagB --out $OUT/runs"; done
  # references in intermittent (hidden_near references are the E1 runs)
  echo "--method b2 --mode intermittent --W $W --seed $s --stage DiagB --out $OUT/runs"
  echo "--method b2_dense --mode intermittent --W $W --seed $s --stage DiagB --out $OUT/runs"
  echo "--method b4 --mode intermittent --W $W --lam 10 --seed $s --stage DiagB --out $OUT/runs"
done; done
} | PYTHONPATH= xargs -P 2 -L 1 python -W ignore -m pilot.hsdl.train 2>&1 | grep -v "Adroit\|wandb:"
echo DIAG_B_DONE
