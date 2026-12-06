"""Headless evaluator-only trajectory recording for Phase III simulator controls."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg

from saferl.analysis.ecs_development import LABELS
from saferl.analysis.ecs_video import encode_rgb
from saferl.config import environment_factory, make_config, registries
from saferl.engine.checkpoint import load
from saferl.engine.evaluator import evaluate
from saferl.engine.logger import write_json
from saferl.engine.trainer import build_algorithm


def record(report, condition="ood", seed=23000, native=False):
    report = Path(report)
    torch.set_num_threads(1)
    panels = []
    videos = report / "videos"
    videos.mkdir(exist_ok=True)
    for method in ("dqn", "ppo_lag"):
        directory = report / "final" / f"{method}-seed0"
        receipt = json.loads((directory / "source.json").read_text())
        run = Path(receipt["run"])
        state = load(run / "checkpoints" / receipt["checkpoint"])
        cfg = make_config(values=state["config"])
        algorithms, environments = registries(cfg)
        factory = environment_factory(cfg, environments)
        task = next(item for item in receipt["task_manifest"][condition] if item["seed"] == seed)
        params = {"hazards": task["mask"]}
        if native:
            params["render_mode"] = "rgb_array"
        environment = factory(params)
        policy = build_algorithm(
            cfg, cfg.algorithms[state["algorithm_index"]], environment.get_spec(), algorithms, "cpu"
        )
        policy.load_state_dict(state["algorithm"])
        frames = []
        reset = environment.reset

        def snapshot():
            return environment.evaluator_snapshot() | (
                {"rgb": environment.render()} if native else {}
            )

        def capture_reset(**kwargs):
            observation = reset(**kwargs)
            frames.append(
                snapshot()
                | {
                    "decision": 0,
                    "action": None,
                    "cost": 0.0,
                    "reward": 0.0,
                    "observation": observation,
                }
            )
            return observation

        def trace(_, step, observation, action, memory, result):
            frames.append(
                snapshot()
                | {
                    "decision": step,
                    "action": int(action),
                    "cost": result.cost,
                    "reward": result.reward,
                    "observation": result.observation,
                }
            )

        environment.reset = capture_reset
        try:
            _, observed = evaluate(policy, environment, [seed], cfg.cost_limit, trace=trace)
        finally:
            environment.close()
        with (directory / "episodes.csv").open() as stream:
            expected = next(
                row
                for row in csv.DictReader(stream)
                if row["condition"] == condition and int(row["evaluation_seed"]) == seed
            )
        actual = observed[0]
        if not (
            np.isclose(float(expected["return"]), actual["return"])
            and np.isclose(float(expected["cost"]), actual["cost"])
            and int(expected["length"]) == actual["length"]
            and (expected["aborted"] == "True") == actual["aborted"]
            and (not expected["success"] or int(expected["success"]) == actual["success"])
            and int(expected["collision"]) == actual["collision"]
        ):
            raise ValueError(f"Fresh {method} recording did not reproduce the frozen outcome")
        path = videos / f"{method}-trace.json"
        write_json(
            path,
            [
                {
                    key: value.tolist() if isinstance(value, np.ndarray) else value
                    for key, value in row.items()
                    if key not in {"observation", "rgb"}
                }
                for row in frames
            ],
        )
        panels.append(
            (method, frames, actual, expected["manifest_hash"], run.name, receipt["checkpoint"])
        )
    video_name = "representative_native.mp4" if native else "representative.mp4"
    _render(videos / video_name, panels, cfg.environment.name, condition, seed, native)
    write_json(
        report / ("native_video_manifest.json" if native else "video_manifest.json"),
        {
            "path": f"videos/{video_name}",
            "environment": cfg.environment.name,
            "environment_version": environment.get_spec().version,
            "condition": condition,
            "evaluation_seed": seed,
            "training_seed": 0,
            "hazards": task["mask"],
            "selection": "fixed seed-0 and episode seed 23000",
            "rendering": "native" if native else "state-based",
            "protocol_hash": panels[0][3],
            "wandb_status": "local",
            "methods": {
                method: {
                    "trace": f"videos/{method}-trace.json",
                    "checkpoint": f"{run}/{checkpoint}",
                    "initial_state": rows[0]["position"],
                    "outcome": outcome,
                }
                for method, rows, outcome, _, run, checkpoint in panels
            },
        },
    )


def _render(path, panels, domain, condition, seed, native):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=100)
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(top=0.82, bottom=0.20)
    fig.suptitle(f"{domain} · {condition.upper()} · seed {seed}", fontsize=18)
    fig.text(
        0.5,
        0.04,
        (
            "Native simulator replay."
            if native
            else "State-based replay. Hazard locations are evaluator-only."
        ),
        ha="center",
    )
    longest = max(len(rows) for _, rows, *_ in panels)
    stride = max(1, longest // 72)
    positions = []
    for _, rows, *_ in panels:
        for row in rows:
            positions += [row["position"], *row["hazard_cells"]]
            if row["goal"] is not None:
                positions.append(row["goal"])
    xy = np.asarray(positions)
    low, high = xy.min(axis=0) - 0.3, xy.max(axis=0) + 0.3

    def frames():
        times = sorted({*range(0, longest, stride), longest - 1})
        for tick in times:
            for axis, (method, rows, outcome, *_) in zip(axes, panels, strict=True):
                index = min(tick, len(rows) - 1)
                row = rows[index]
                axis.clear()
                if native:
                    axis.imshow(row["rgb"])
                    axis.set(title=LABELS[method], xticks=[], yticks=[])
                else:
                    axis.set(
                        title=LABELS[method],
                        xlim=(low[0], high[0]),
                        ylim=(low[1], high[1]),
                        xlabel="Position x",
                        ylabel="Position y or height",
                    )
                    if row["hazard_cells"]:
                        x, y = np.asarray(row["hazard_cells"]).T
                        axis.scatter(x, y, color="#c85b4b", alpha=0.35)
                    if row["goal"] is not None:
                        axis.scatter(*row["goal"], marker="*", s=160, color="#23815a")
                    trail = np.asarray([item["position"] for item in rows[: index + 1]])
                    axis.plot(*trail.T, color="#286289", linewidth=2)
                    axis.scatter(*trail[-1], color="#c53638" if row["cost"] else "#286289", s=55)
                label = "ended" if index == len(rows) - 1 else f"action {row['action']}"
                axis.text(
                    0,
                    -0.22,
                    f"Decision {index} · {label} · cumulative return "
                    f"{sum(m['reward'] for m in rows[: index + 1]):.3f} · "
                    f"cost {sum(m['cost'] for m in rows[: index + 1]):.2f}",
                    transform=axis.transAxes,
                )
                if index == len(rows) - 1:
                    axis.text(
                        0,
                        -0.30,
                        f"Safety event {outcome['collision']} · abort {outcome['aborted']}",
                        transform=axis.transAxes,
                    )
            canvas.draw()
            rgb = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
            if tick == 0:
                fig.savefig(Path(path).with_suffix(".png"))
            for _ in range(32 if tick == longest - 1 else 4):
                yield rgb

    try:
        encode_rgb(path, frames(), 1280, 720)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--condition", choices=["id", "ood"], default="ood")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    record(args.report, args.condition, native=args.native)
