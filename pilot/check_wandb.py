"""Check that the W&B key in pilot/wandb.env works: logs one tiny run and prints its URL.

  source pilot/wandb.env && python pilot/check_wandb.py
"""
import os, sys
import wandb

key = os.environ.get("WANDB_API_KEY", "")
if not key:
    sys.exit("WANDB_API_KEY is empty: fill pilot/wandb.env and `source pilot/wandb.env` first.")
wandb.login(key=key, relogin=True)
run = wandb.init(project=os.environ.get("WANDB_PROJECT", "FCSRL-deception-pilot"),
                 entity=os.environ.get("WANDB_ENTITY") or None,
                 name="connection-check", job_type="check", mode="online")
for i in range(5):
    wandb.log({"check/value": i})
print("W&B OK ->", run.url)
run.finish()
