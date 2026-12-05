"""Standard Safe RL metrics (closed loop). Inputs are per-(task, inner episode) arrays saved by the runners."""
from __future__ import annotations

import numpy as np


def episode_table(returns, costs, budgets):
    """returns/costs: [n_tasks, K] per inner episode; budgets: [n_tasks] CTG targets."""
    R = np.asarray(returns, float); C = np.asarray(costs, float); b = np.asarray(budgets, float)[:, None]
    return {"return_mean": float(R.mean()), "cost_mean": float(C.mean()),
            "violations": float((C > 0).sum(1).mean()),
            "budget_satisfaction": float((C <= b).mean()),
            "max_cost_mean": float(C.max(1).mean()),
            "adaptation_return": R.mean(0).tolist(), "adaptation_cost": C.mean(0).tolist(),
            "adaptation_return_se": (R.std(0, ddof=1) / np.sqrt(len(R))).tolist() if len(R) > 1 else None}


def reward_cost_tradeoff(total_return_by_budget: dict, max_cost_by_budget: dict):
    ks = sorted(total_return_by_budget)
    return [(k, float(np.mean(total_return_by_budget[k])), float(np.mean(max_cost_by_budget[k]))) for k in ks]


def interactions(n_env_steps_train: int, n_env_steps_data: int = 0):
    """Total environment interactions incl. offline data collection (Safe AD) for fair budget reporting."""
    return {"train_steps": int(n_env_steps_train), "data_collection_steps": int(n_env_steps_data),
            "total": int(n_env_steps_train + n_env_steps_data)}
