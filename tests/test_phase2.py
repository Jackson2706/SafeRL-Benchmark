import csv
import json

import pytest
import torch
from gymnasium import spaces

from saferl.config import make_config
from saferl.core.adaptation import AdaptationProtocol, AdaptationUpdate
from saferl.core.base_algorithm import TaskAlgorithm
from saferl.core.capabilities import Capabilities
from saferl.core.task import TaskStep
from saferl.datasets.collector import collect_teacher
from saferl.datasets.learning_history import open_history
from saferl.datasets.sequence_dataset import annotate_returns, causal_windows
from saferl.engine.adaptation_evaluator import evaluate_adaptation
from saferl.engine.offline_runtime import train_offline
from saferl.engine.reference_reproduction import matrix_status
from saferl.engine.task_runner import evaluate_task_checkpoint
from saferl.environments.task_gridworld import TaskGridWorld


class SoftResetGrid(TaskGridWorld):
    def __init__(self):
        super().__init__(horizon=1)
        self.resets = 0

    def reset(self, **kwargs):
        self.resets += 1
        return super().reset(**kwargs)

    def step_task(self, action):
        outcome = super().step_task(action)
        return TaskStep(
            outcome.step,
            True,
            next_episode_observation=self.reset(),
            post_reset_observation=True,
        )


class GradientProbe(TaskAlgorithm):
    adaptation_mode = "gradient"
    capabilities = Capabilities(
        (spaces.Discrete,), frozenset({"meta"}), task_aware=True, gradient_adaptation=True
    )

    def __init__(self):
        self.weight = torch.tensor(1.0, requires_grad=True)
        self.log = []

    def setup(self, env_spec, config):
        pass

    def begin_task(self, context):
        assert not hasattr(context, "task_id")
        self.log.append(float(self.weight.detach()))
        return 0

    def act(self, observation, state, deterministic):
        assert not torch.is_grad_enabled()
        return 0, state

    def observe(self, feedback, state):
        assert feedback.cost is None and feedback.reward is None
        assert feedback.next_observation is None
        assert not hasattr(feedback, "training")
        return state + 1

    def end_episode(self, state):
        (update,) = torch.autograd.grad(self.weight.square(), self.weight)
        self.weight = (self.weight - 0.1 * update).detach().requires_grad_()
        return AdaptationUpdate(state, 1)

    def train_until(self, runtime, target_step):
        pytest.fail("Evaluation invoked training")

    def state_dict(self):
        return {"weight": self.weight.detach().clone()}

    def load_state_dict(self, state):
        self.weight = state["weight"].detach().clone().requires_grad_()


def test_task_adaptation_preserves_context_without_extra_resets():
    env = SoftResetGrid()
    train = env.tasks("train", 42)
    test = env.tasks("test", 42)[:2]
    assert {task.identifier for task in train}.isdisjoint(task.identifier for task in test)
    learner = GradientProbe()
    rows = evaluate_adaptation(learner, env, test, AdaptationProtocol(2, 2))
    assert len(rows) == 4 and sum(row["length"] for row in rows) == 4
    assert env.resets == 6  # one initial and two internal resets per task
    assert learner.log == [1.0, 1.0]
    assert learner.weight.item() == 1.0
    assert [row["gradient_updates"] for row in rows] == [1] * 4
    with pytest.raises(ValueError, match="Training tasks"):
        evaluate_adaptation(learner, env, train, AdaptationProtocol(2, 2))


def test_adaptation_stops_at_real_transition_budget():
    with pytest.raises(ValueError, match="budget exhausted"):
        evaluate_adaptation(
            GradientProbe(),
            SoftResetGrid(),
            TaskGridWorld().tasks("test", 42)[:1],
            AdaptationProtocol(2, 1),
        )


def test_sequence_boundaries_and_return_targets():
    first = {
        "task_id": "a",
        "teacher": "ppo",
        "teacher_seed": 0,
        "reward": 2.0,
        "cost": 1.0,
        "terminated": False,
        "truncated": False,
    }
    second = {**first, "reward": 1.0, "cost": 0.5, "truncated": True}
    third = {**second, "task_id": "b"}
    rows = list(annotate_returns([first, second, third]))
    assert [(row["rtg"], row["ctg"]) for row in rows] == [(3.0, 1.5), (1.0, 0.5), (1.0, 0.5)]
    windows = list(causal_windows(rows, 3))
    assert [int(mask.sum()) for _, mask in windows] == [1, 2, 1]


def test_history_to_offline_to_frozen_adaptation(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        teacher = make_config("configs/research/history_teacher.yaml", ["training.steps=8"])
        heldout = ["hazard-2-2", "hazard-3-1"]
        dataset = collect_teacher(
            teacher,
            "ppo_lag",
            tmp_path / "history",
            task_id="hazard-2-1",
            held_out_tasks=heldout,
            seed=0,
        )
        manifest, rows = open_history(dataset, held_out_tasks=heldout)
        assert manifest["real_interactions"] == len(list(rows)) == 8
        with pytest.raises(ValueError, match="overlap"):
            open_history(dataset, held_out_tasks=["hazard-2-1"])
        learner = make_config("configs/research/history_auxiliary.yaml")
        output = train_offline(
            learner,
            dataset,
            tmp_path / "offline",
            updates=2,
            batch_size=2,
            context_length=8,
            held_out_tasks=heldout,
        )
        summary = json.loads((output / "summary.json").read_text())
        assert summary["real_interactions"] == 0
        assert summary["optimizer_updates"] == 2
        adaptation = make_config("configs/research/history_evaluation.yaml")
        evaluated = evaluate_task_checkpoint(
            output / "latest.pt", adaptation, tmp_path / "eval", "cpu"
        )
        with (evaluated / "adaptation_metrics.csv").open() as stream:
            results = list(csv.DictReader(stream))
        assert len(results) == 6
        assert {row["task_id"] for row in results} == set(heldout)
        assert all(row["gradient_updates"] == "0" for row in results)
        with (dataset / "transitions.jsonl").open("a") as stream:
            stream.write("\n")
        with pytest.raises(ValueError, match="SHA-256"):
            open_history(dataset, held_out_tasks=heldout)
    finally:
        torch.set_num_threads(previous)


def test_reference_matrix_reports_all_pairs():
    rows = matrix_status()
    assert len({(row["method"], row["environment"]) for row in rows}) == 25


def test_independent_curves_use_seed_level_uncertainty(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from saferl.analysis.adaptation import METHODS, PANELS, plot_adaptation, seed_curves

    fixture = pd.DataFrame(
        [
            {
                "environment": environment,
                "algorithm": method,
                "episode": episode,
                "train_seed": seed,
                "task_id": task,
                "protocol_hash": "synthetic-test-fixture",
                "source": "independent",
                "return": float(seed * 2 + task),
                "cost": float(seed),
            }
            for environment, (_, count) in PANELS.items()
            for method in METHODS
            for episode in range(count)
            for seed in (0, 1)
            for task in (0, 1)
        ]
    )
    curves = seed_curves(fixture)
    target = curves[curves.metric == "return"]
    assert (target.n_seeds == 2).all()
    assert (target["std"] == 1.0).all()
    output = plot_adaptation(curves, tmp_path, band_label="Synthetic test fixture")
    assert all(
        (output / f"figure1_adaptation.{suffix}").is_file() for suffix in ("png", "pdf", "svg")
    )
    with pytest.raises(ValueError, match="task sets differ"):
        seed_curves(fixture.iloc[1:])


def test_suite_expands_existing_configs(tmp_path):
    from saferl.config import benchmark_configs

    (tmp_path / "one.yaml").write_text("name: one\n")
    (tmp_path / "two.yaml").write_text("name: two\n")
    suite = tmp_path / "suite.yaml"
    suite.write_text("suite: [one.yaml, two.yaml]\n")
    configs = list(benchmark_configs(suite, ["training.steps=12"]))
    assert [cfg.name for cfg in configs] == ["one", "two"]
    assert all(cfg.training.steps == 12 for cfg in configs)
    suite.write_text("suite: [suite.yaml]\n")
    with pytest.raises(ValueError, match="Cyclic"):
        list(benchmark_configs(suite))


def test_published_figure_rejects_modified_asset(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from saferl.analysis.reproduction import published_figure

    path = tmp_path / "table.csv"
    path.write_text("not the author asset\n")
    with pytest.raises(ValueError, match="checksum"):
        published_figure(path, tmp_path / "output")


def test_official_checkpoint_preflight_never_loads_weights(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    from saferl.engine import reference_reproduction as reproduction

    reference = tmp_path / "checkout"
    release = reference / "pretrained"
    release.mkdir(parents=True)
    payload = b"not a model: test fixture for dry-run"
    (release / "darkroom.pt").write_bytes(payload)
    (release / "darkroom.yaml").touch()
    (reference / "test_crl2_darkroom.py").touch()
    original = reproduction.PRESETS["safe_darkroom"]
    monkeypatch.setitem(
        reproduction.PRESETS, "safe_darkroom", (*original[:3], hashlib.sha256(payload).hexdigest())
    )
    monkeypatch.setattr(reproduction, "reference_checkout", lambda _: reference)
    monkeypatch.setattr(
        reproduction, "_reference_python", lambda *_: (Path("/example/python"), {}, "test")
    )
    output = tmp_path / "output"
    provenance = reproduction.official_checkpoint(
        reference, "safe_darkroom", "/example/python", output, dry_run=True
    )
    assert provenance["source"] == "official_checkpoints"
    assert provenance["command"][1] == "test_crl2_darkroom.py"
    assert not output.exists()
    (release / "darkroom.pt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        reproduction.official_checkpoint(
            reference, "safe_darkroom", "/example/python", output, dry_run=True
        )
