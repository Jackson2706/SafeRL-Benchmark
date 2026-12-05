"""Logging. W&B is prepared but disabled unless a config explicitly enables it AND the caller passes allow_wandb=True.

The API key is read from pilot/wandb.env by the wandb client environment, never from code or configs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_PROJECT = "SafetyRL"
DEFAULT_TAGS = ("bcsi",)


class RunLogger:
    def __init__(self, cfg: dict, out_dir, allow_wandb: bool = False):
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.jsonl = open(self.out / "metrics.jsonl", "a")
        self.wb = None
        wcfg = (cfg.get("logging") or {}).get("wandb") or {}
        if allow_wandb and wcfg.get("enabled", False):
            import wandb  # imported lazily so that dry runs never touch W&B
            self.wb = wandb.init(project=wcfg.get("project", DEFAULT_PROJECT), group=wcfg.get("group"),
                                 name=wcfg.get("name") or cfg.get("experiment_id"),
                                 tags=list(DEFAULT_TAGS) + list(wcfg.get("tags", [])),
                                 config={k: v for k, v in cfg.items() if not k.startswith("_")})

    def log(self, row: dict, step=None):
        self.jsonl.write(json.dumps({"step": step, **row}, default=float) + "\n"); self.jsonl.flush()
        if self.wb is not None:
            self.wb.log(row, step=step)

    def close(self):
        self.jsonl.close()
        if self.wb is not None:
            self.wb.finish()
