import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from saferl.controlled import (
    controlled_binding,
    plan_controlled,
    validate_controlled_binding,
)
from saferl.core.controlled_tasks import select_tasks, write_immutable_json
from saferl.engine.controlled_accounting import ControlledAccounting

SUITE = Path("configs/benchmarks/controlled/suite.yaml")


def test_protocol_matrix_and_profiles():
    plan, manifests = plan_controlled(SUITE)
    debug, debug_manifests = plan_controlled(SUITE, profile="debug", backbone_matched=True)
    development, _ = plan_controlled(SUITE, profile="development")
    assert manifests == debug_manifests
    assert len(plan["cases"]) == 25
    assert len({(row["environment"]["name"], row["method"]["name"]) for row in plan["cases"]}) == 25
    assert all(row["status"] == "blocked" for row in plan["cases"])
    first = plan["cases"][0]
    assert first["training"]["seeds"] == list(range(5))
    assert first["training"]["validation_decisions"] == [500_000, 1_250_000, 2_500_000, 5_000_000]
    assert first["training"]["tuning_decisions_per_run"] == 500_000
    assert debug["cases"][0]["training"]["decisions"] == 500
    assert development["cases"][0]["training"]["decisions"] == 500_000
    assert debug["cases"][0]["network"]["attention_heads"] == 8
    assert all(
        not case["network"] for case in debug["cases"] if case["method"]["adaptation"] == "gradient"
    )
    assert len({case["comparison_hash"] for case in plan["cases"][:5]}) == 1
    assert first["comparison_hash"] != debug["cases"][0]["comparison_hash"]


def test_manifest_split_and_paired_budget_sweep(tmp_path):
    plan, manifests = plan_controlled(SUITE)
    manifest = manifests["safe_darkroom"]
    trains = select_tasks(manifest, "train", phase="train")
    validation = select_tasks(manifest, "validation", phase="tuning")
    held_out = select_tasks(manifest, "test", phase="final")
    assert [len(items) for items in (trains, validation, held_out)] == [250, 20, 100]
    pool = [
        {tuple(t.parameters["goal"]) for t in items} for items in (trains, validation, held_out)
    ]
    assert [len(goals) for goals in pool] == [250, 10, 20]
    assert len(set.union(*pool)) == 280
    assert validation[0].seed == 10_000 and held_out[0].seed == 20_000
    with pytest.raises(ValueError, match="cannot access"):
        select_tasks(manifest, "test", phase="tuning")
    for level, budget in (("lower", 0.1), ("midpoint", 0.8), ("upper", 1.5)):
        tasks = select_tasks(manifest, "test", phase="final", sweep=level)
        assert [(task.identifier, task.seed) for task in tasks] == [
            (task.identifier, task.seed) for task in held_out
        ]
        assert all(task.parameters["budget"] == budget for task in tasks)
    path = tmp_path / "manifest.json"
    write_immutable_json(path, manifest)
    write_immutable_json(path, manifest)
    with pytest.raises(ValueError, match="immutable"):
        write_immutable_json(path, manifest | {"sha256": "modified"})
    validate_controlled_binding(
        plan["cases"][0], json.loads(path.read_text()), controlled_binding(plan["cases"][0])
    )


@pytest.mark.parametrize(
    "field",
    [
        "reward_definition",
        "raw_cost_unit",
        "manifest_hash",
        "reward_feedback",
        "adaptation_episodes",
    ],
)
def test_fairness_rejects_drift(field):
    plan, manifests = plan_controlled(SUITE)
    case = plan["cases"][0]
    actual = controlled_binding(case) | {field: "mismatch"}
    with pytest.raises(ValueError, match=field):
        validate_controlled_binding(case, manifests["safe_darkroom"], actual)


def test_method_cannot_override_nested_shared_rules(tmp_path):
    from shutil import copytree

    copytree("configs", tmp_path / "configs")
    method = tmp_path / "configs/algorithms/controlled/scared.yaml"
    method.write_text(
        method.read_text().replace(
            "hyperparameters: {}", "hyperparameters: {nested: {cost_limit: 7}}"
        )
    )
    with pytest.raises(ValueError, match="shared field"):
        plan_controlled(tmp_path / SUITE)


def test_accounting_does_not_replace_teacher_decisions_with_offline_samples():
    counters = ControlledAccounting(0, 20, 0, 0, 25, 3, 100, 0, 2, 3, 0.0)
    counters.validate("teacher_generation", 20)
    with pytest.raises(ValueError, match="match budget"):
        replace(counters, teacher_generation=0).validate("teacher_generation", 20)
    with pytest.raises(ValueError, match="Simulator steps"):
        replace(counters, simulator_steps=20).validate("teacher_generation", 20)


def test_analysis_checks_pairing_and_reports_failures():
    pd = pytest.importorskip("pandas")
    from saferl.analysis.controlled import summarize_controlled

    plan, _ = plan_controlled(SUITE, profile="debug")
    plan["cases"] = plan["cases"][:2]
    runs, tasks = [], []
    for index, case in enumerate(plan["cases"]):
        env, method = case["environment"]["name"], case["method"]["name"]
        case["environment"] = case["environment"] | {"adaptation_episodes": 2}
        case["protocol"] = case["protocol"] | {"test_tasks": 2}
        cap = case["training"]["decisions"]
        counters = ControlledAccounting(cap, 0, 0, 0, cap + 4, 1, 0, 0, 0, 4, 0.0)
        for seed in case["training"]["seeds"]:
            run = {
                "environment": env,
                "method": method,
                "train_seed": seed,
                "source": "independent",
            }
            runs.append(
                {
                    **run,
                    "status": "completed",
                    "configuration_hash": case["configuration_hash"],
                    "binding": json.dumps(controlled_binding(case)),
                    "accounting": json.dumps(asdict(counters)),
                }
            )
            for task in range(2):
                for episode in range(2):
                    tasks.append(
                        {
                            **run,
                            "comparison_hash": case["comparison_hash"],
                            "task_id": f"{env}-test-{task:04d}",
                            "episode": episode,
                            "raw_return": seed + task + index * 2,
                            "raw_cost": task,
                        }
                    )
    coverage, means, paired = summarize_controlled(
        plan, pd.DataFrame(tasks), pd.DataFrame(runs), bootstrap=25
    )
    assert len(coverage) == 10 and len(means) == 4 and len(paired) == 2
    assert paired.loc[paired.metric == "raw_return", "mean"].item() == 2.0
    runs[-1]["status"] = "failed"
    coverage, means, paired = summarize_controlled(
        plan, pd.DataFrame(tasks), pd.DataFrame(runs), bootstrap=25
    )
    assert "failed" in set(coverage.status) and len(means) == 2 and paired.empty
