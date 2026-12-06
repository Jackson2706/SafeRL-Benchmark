from pathlib import Path

from saferl.config import make_config
from saferl.engine.decision_metrics import DecisionMetrics
from saferl.engine.ecs_experiment import CONDITIONS, manifest
from saferl.engine.wandb_reporting import export_run, payloads


def test_development_manifest_is_balanced_and_disjoint():
    cfg = make_config("configs/benchmarks/compositional_safety/phase2.yaml")
    assert len(cfg.algorithms) == 6 and list(cfg.training.seeds) == [0, 1, 2]
    assert list(cfg.evaluation.milestones) == [10000, 25000, 50000]
    rows = manifest(cfg.evaluation.reserved_test_seeds)
    for condition in CONDITIONS:
        assert sum(item["condition"] == condition for item in rows) == 100
    assert {item["hazards"] for item in rows if item["condition"] == "seen"} == set(range(7))
    assert set(cfg.evaluation.seeds).isdisjoint(item["seed"] for item in rows)


def test_pooled_denominators():
    base = dict(
        count_covered=1,
        count_oracle=1,
        count_false_certified=0,
        count_oracle_certified=0,
        count_safe=0,
        count_candidates=1,
        count_decision_steps=1,
        count_infeasible=1,
        count_unresolved_decisions=1,
        risk_interval_width=1,
    )
    second = base | dict(count_oracle=3, count_covered=0, count_candidates=3, risk_interval_width=0)
    metrics = DecisionMetrics.pooled([base, second])
    assert metrics["risk_bound_coverage"] == 0.25
    assert metrics["mean_interval_width"] == 0.25
    assert metrics["false_certification_rate"] is None


def test_wandb_namespaces_and_disabled(tmp_path):
    rows = payloads(
        [{"step": "100", "gradient_updates": "4", "episode_return": "-1"}],
        [],
        [{"condition": "seen", "budget": "100", "mean_collision": "0", "mean_success": "0.3"}],
    )
    assert rows == [
        (
            100,
            {
                "train/real_interactions": 100,
                "train/gradient_updates": 4,
                "train/episode_return": -1,
                "eval/seen/success_rate": 0.3,
                "eval/seen/physical_failure_rate": 0,
            },
        )
    ]
    (tmp_path / "metadata.json").write_text("{}")
    assert export_run(tmp_path, tmp_path, Path(tmp_path), "disabled") == {"status": "disabled"}


def test_wandb_resume_and_failure_without_credentials(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    metadata = {"run_id": "fixture-seed", "method": "dqn", "seed": 0}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    (tmp_path / "config.yaml").write_text(
        "network: {}\ntraining: {steps: 10}\nalgorithms: [{label: '', name: dqn, kwargs: {}}]"
    )
    (tmp_path / "train_metrics.csv").write_text("step,gradient_updates\n10,1\n")
    (tmp_path / "eval_metrics.csv").write_text("step,scenario\n")
    (tmp_path / "final_metrics.csv").write_text("budget,condition,mean_success\n10,seen,1\n")
    events = []
    run = SimpleNamespace(
        define_metric=lambda *a, **kw: None,
        step=0,
        finish=lambda: None,
        log=lambda values, step: events.append((step, values)),
        url="https://example.invalid/run",
    )

    def start(**kwargs):
        assert kwargs["id"] == metadata["run_id"]
        assert "test-secret" not in json.dumps(kwargs["config"])
        if kwargs["mode"] == "online":
            assert kwargs["resume"] == "allow"
        return run

    monkeypatch.setenv("WANDB_API_KEY", "test-secret")
    sdk = SimpleNamespace(init=start, Settings=lambda **kw: None)
    offline = export_run(tmp_path, tmp_path, tmp_path, "offline", sdk)
    assert offline["status"] == "offline" and offline["url"] is None
    assert events[0][0] == 10 and events[0][1]["eval/seen/success_rate"] == 1

    def bad(**kwargs):
        raise RuntimeError("test-secret")

    failed = export_run(
        tmp_path,
        tmp_path,
        tmp_path,
        "online",
        SimpleNamespace(init=bad, Settings=lambda **kw: None),
    )
    assert (
        failed["status"] == "failed"
        and "test-secret" not in (tmp_path / "wandb_export.json").read_text()
    )
    assert export_run(tmp_path, tmp_path, tmp_path, "online", sdk)["status"] == "synced"


def test_resolution_preserves_no_probe_censoring():
    from saferl.analysis.ecs_adaptation import certification_trace

    item = {
        "task": "test-0",
        "task_parameters": {"world": "positive", "probe": False},
        "interaction": 1,
        "action": 0,
        "cost": 0,
        "certificate": {"safe": [0], "unresolved": [1], "unsafe": [], "gap": 1.0},
    }
    result = certification_trace([item])[0]
    assert result["initially_unresolved"]
    assert result["censored_at"] == 1 and result["interactions_to_resolution"] is None


def test_report_uses_independent_seeds_and_wilson():
    import pandas as pd

    from saferl.analysis.ecs_development import _wilson, seed_statistics

    frame = pd.DataFrame(
        {
            "method": ["ecs_rl"] * 3,
            "condition": ["seen"] * 3,
            "seed": [0, 1, 2],
            "mean_return": [0.5, 0.6, 0.7],
        }
    )
    stats = seed_statistics(frame, ["mean_return"]).iloc[0]
    assert stats.n == 3 and abs(stats.sd - 0.1) < 1e-8
    lower, upper = _wilson(0, 100)
    assert lower == 0 and 0.03 < upper < 0.04


def test_action_generator_restoration():
    from saferl.engine.runtime import Runtime
    from saferl.environments.compositional_gridworld import CompositionalGridWorld

    env = CompositionalGridWorld()
    original = Runtime([env], 44)
    original.target = 1
    original.collect(env.get_spec().action_space.sample())
    snapshot = original.state_dict()
    expected = [env.get_spec().action_space.sample() for _ in range(15)]
    next_env = CompositionalGridWorld()
    resumed = Runtime([next_env], 44)
    assert resumed.load_state_dict(snapshot)
    assert [next_env.get_spec().action_space.sample() for _ in range(15)] == expected


def test_staged_checkpoint_and_frozen_manifest_evaluation(tmp_path):
    import csv

    from saferl.engine.checkpoint import load
    from saferl.engine.ecs_experiment import evaluate_case
    from saferl.engine.trainer import run

    cfg = make_config(
        "configs/benchmarks/compositional_safety/phase2.yaml",
        overrides=[
            "training.steps=32",
            "training.device=cpu",
            "training.seeds=[0]",
            "evaluation.milestones=[16,32]",
            "evaluation.seeds=[31110]",
            "evaluation.reserved_test_seeds=[32100,32101]",
            f"logging.results={tmp_path}",
        ],
    )
    directory = run(cfg, 0, 0, stop_at=16)
    run(cfg, 0, 0, resume=directory / "checkpoints/latest.pt", stop_at=32)
    assert (
        load(directory / "checkpoints/step-16.pt")["runtime"]["counters"]["real_interactions"] == 16
    )
    assert (
        load(directory / "checkpoints/step-32.pt")["runtime"]["counters"]["real_interactions"] == 32
    )
    tasks = manifest(cfg.evaluation.reserved_test_seeds)
    final = Path(evaluate_case(directory, 32, tasks, tmp_path / "final"))
    with (final / "final_episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    assert all(row["diagnostic_interactions"] == "0" for row in rows)
    assert {row["condition"] for row in rows} == set(CONDITIONS)
