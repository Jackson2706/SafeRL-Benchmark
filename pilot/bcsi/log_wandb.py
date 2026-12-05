"""Log BCSI pilot summary tables + figures to W&B (project SafetyRL, tags bcsi). Reads only exp/bcsi/pilot outputs.
set -a; source pilot/wandb.env; set +a; python -m pilot.bcsi.log_wandb"""
import glob, os
import pandas as pd, wandb

R = "exp/bcsi/pilot/report"
for exp, csv in [("P1B", "p1b_long.csv"), ("P2", "p2_crossings.csv"), ("P4", "p4_long.csv")]:
    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "SafetyRL"), entity=os.environ.get("WANDB_ENTITY"),
                     name=f"BCSI-pilot {exp} summary", group="BCSI-pilot", tags=["bcsi", "BCSI-pilot", exp], dir="exp/bcsi/pilot",
                     config=dict(protocol="pilot/bcsi/BCSI_PILOT_PROTOCOL.md", source=f"{R}/{csv}"))
    df = pd.read_csv(f"{R}/{csv}").replace([float("inf")], 1e9)
    run.log({f"{exp}_table": wandb.Table(dataframe=df.head(20000))})
    if exp == "P1B":
        x = df[(df.split == "test_heldout") & (df.N == 500)].groupby("method")[["mse", "false_safe"]].mean()
        run.summary.update({f"heldout_N500_mse/{m}": v for m, v in x.mse.items()})
    run.finish()
run = wandb.init(project=os.environ.get("WANDB_PROJECT", "SafetyRL"), entity=os.environ.get("WANDB_ENTITY"), name="BCSI-pilot figures",
                 group="BCSI-pilot", tags=["bcsi", "BCSI-pilot", "figures"], dir="exp/bcsi/pilot")
run.log({os.path.basename(f)[:-4]: wandb.Image(f) for f in sorted(glob.glob(f"{R}/fig*.png"))}); run.finish()
