#!/bin/bash
# Diagnostic D: context-dependent safety (2 regions, region revealed after the silent failure).
# lambda in {1,10,100} picked on seed 99 per (arm, W) by own-head decision-risk MSE; then seeds 0-2. W&B stage "DiagD".
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fcsrl
cd /home/jackson/FCSRL; set -a; source pilot/wandb.env; set +a
OUT=exp/hsdl/diag_d; mkdir -p $OUT
AUXARMS="d_marg_shared d_marg d_query_all d_query_rand d_hind_query d_hind_ctx"
for m in $AUXARMS; do for W in 0 10; do for l in 1 10 100; do
  echo "--method $m --W $W --lam $l --seed 99 --stage DiagD-lambda-select --out $OUT/lamsel"; done; done; done | \
  PYTHONPATH= xargs -P 2 -L 1 python -W ignore -m pilot.hsdl.train_d 2>&1 | grep -v "Adroit\|wandb:"
PYTHONPATH= python - <<'PY' > $OUT/lambda.json
import glob, json
best = {}
for f in glob.glob("exp/hsdl/diag_d/lamsel/*/metrics.json"):
    r = json.load(open(f)); c = r["config"]; k = f"{c['method']}|{c['W']}"; v = r["head_mse_T"]
    if k not in best or v < best[k][1]: best[k] = (c["lam"], v)
print(json.dumps({k: v[0] for k, v in best.items()}))
PY
echo "lambda: $(cat $OUT/lambda.json)"
for s in 0 1 2; do for W in 0 10; do
  echo "--method d_term --W $W --seed $s --out $OUT/runs"
  for m in $AUXARMS; do l=$(PYTHONPATH= python -c "import json;print(json.load(open('$OUT/lambda.json'))['$m|$W'])")
    echo "--method $m --W $W --lam $l --seed $s --out $OUT/runs"; done
done; done | PYTHONPATH= xargs -P 2 -L 1 python -W ignore -m pilot.hsdl.train_d 2>&1 | grep -v "Adroit\|wandb:"
echo DIAG_D_DONE
