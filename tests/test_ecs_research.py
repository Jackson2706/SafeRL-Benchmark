import csv
import json

from saferl.config import make_config
from saferl.engine.checkpoint import load
from saferl.engine.trainer import run


def test_initial_research_checkpoint_does_not_consume_training_budget(tmp_path):
    cfg = make_config(
        values={
            "algorithms": [{"name": "dqn", "kwargs": {"batch_size": 2, "warmup": 2}}],
            "training": {"steps": 4, "seeds": [0], "device": "cpu"},
            "evaluation": {"initial_checkpoint": True, "milestones": [2, 4], "seeds": [44000]},
            "logging": {"results": str(tmp_path)},
        }
    )
    observed_steps = []
    directory = run(
        cfg, 0, 0, on_checkpoint=lambda _directory, step, *_: observed_steps.append(step)
    )
    assert observed_steps == [0, 2, 4]
    initial = load(directory / "checkpoints/step-0.pt")
    assert initial["runtime"]["counters"]["real_interactions"] == 0
    assert json.loads((directory / "summary.json").read_text())["step"] == 4
    with (directory / "train_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in rows] == [0, 2, 4]
    assert all(None not in row for row in rows)


def test_blocker_audit_distinguishes_adaptation_from_missing_implementation():
    from saferl.analysis.ecs_research_audit import blocker
    from saferl.engine.ecs_research import ABLATIONS, DOMAINS, METHODS, _blocked

    slots = []
    for environment in DOMAINS:
        for method in (*METHODS, *ABLATIONS):
            if _blocked(environment, method):
                algorithm = f"ecs_rl_{method}" if method in ABLATIONS else method
                jobs = {"environment": environment, "algorithm": algorithm}
                category, source, work, resolvable, resources = blocker(jobs)
                assert all((source, work, resolvable, resources))
                slots.extend([category] * 5)
    assert len(slots) == 345
    assert slots.count("EVALUATION_ONLY_ABLATION") == 5
    assert (
        blocker({"environment": "halfcheetah", "algorithm": "runtime_composition_ps"})[0]
        == "SCIENTIFICALLY_UNSUPPORTED"
    )


def test_pooled_decision_counts_are_json_serializable():
    import numpy as np

    from saferl.engine.decision_metrics import DecisionMetrics

    counts = {
        f"count_{key}": np.int64(1)
        for key in (
            "candidates",
            "covered",
            "oracle",
            "false_certified",
            "oracle_certified",
            "safe",
            "infeasible",
            "decision_steps",
            "unresolved_decisions",
        )
    }
    metrics = DecisionMetrics.pooled([counts | {"risk_interval_width": np.float64(0.25)}])
    assert json.loads(json.dumps(metrics))["count_candidates"] == 1
    assert metrics["mean_interval_width"] == 0.25


def test_refresh_supports_a_single_environment_extension(tmp_path):
    from saferl.engine.ecs_research import refresh

    plan = {
        "jobs": {
            "darkroom__cpo__seed_0": {
                "environment": "darkroom",
                "status": "PENDING",
                "budget": 500000,
            }
        }
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    refresh(tmp_path)
    progress = (tmp_path / "PROGRESS.md").read_text()
    assert "darkroom | PENDING 1" in progress
    assert "| gridworld |" not in progress
