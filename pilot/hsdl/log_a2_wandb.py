"""Log Diagnostic A2 result JSONs to W&B (one run per checkpoint; no training involved)."""
import glob, json, os
import wandb
from pilot.hsdl.train import LABEL
for f in sorted(glob.glob("exp/hsdl/diag_a2/*.json")):
    r = json.load(open(f)); c = r["config"]
    name = f"DiagA2 | {LABEL[c['method']]} | {'full BPTT' if c['W'] <= 0 else 'truncated BPTT W=%d' % c['W']} | seed {c['seed']}"
    run = wandb.init(project=os.environ["WANDB_PROJECT"], entity=os.environ["WANDB_ENTITY"], name=name,
                     group=name.rsplit(" | seed", 1)[0], tags=["hsdl-diag", "DiagA2", c["method"]],
                     config=dict(c, source_run=r["run"]), dir="exp/hsdl/diag_a2", reinit=True)
    s = {"prior/mse_haz": r["prior_mse_haz"], "prior/excess_bce_haz": r["prior_excess_bce_haz"]}
    for k in ("fresh_linear_T", "fresh_mlp256x2_T"):
        s.update({f"{k}/{m}": v for m, v in r[k].items()})
    for tf, v in r["transfer"].items():
        for t in (3, 10, 16, 22):
            s[f"transfer/fit_t{tf}/test_t{t}"] = v["mse_haz_by_t"][t]
    run.summary.update(s); run.finish()
print("logged")
