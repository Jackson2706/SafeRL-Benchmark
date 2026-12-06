"""Create trace-faithful GridWorld demonstrations and encode RGB frames without a display."""

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg

from saferl.analysis.ecs_development import LABELS
from saferl.engine.logger import write_json

ACTIONS = ("advance", "cross", "assay", "stop")
CELLS = np.array([(0, 0), (1, 0), (2, 0), (2, 1), (0, 1)])
NAMES = ("Start", "Detour", "Delivery", "Shortcut", "Failure")


def encode_rgb(path, frames, width, height, fps=25):
    """Encode synchronized RGB frames to H.264. Suitable for native evaluator frames too."""
    path = Path(path)
    temporary = path.with_suffix(".tmp.mp4")
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-threads",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in frames:
                if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                    raise ValueError("Expected fixed-size RGB uint8 frames")
                encoder.stdin.write(frame.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the video")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _panel(ax, name, rows, outcome, time):
    completed = time >= len(rows)
    row = rows[min(time, len(rows) - 1)]
    history = np.array([CELLS[item["observation"]["position"]] for item in rows[: time + 1]])
    ax.set(xlim=(-0.35, 2.35), ylim=(-0.6, 1.24), xticks=[], yticks=[], title=name)
    for (x, y), label in zip(CELLS, NAMES, strict=True):
        ax.scatter(x, y, s=90, color="#adb9c4", zorder=1)
        ax.text(x, y + 0.16, label, fontsize=8, ha="center")
    logged = rows[: time + 1]
    boundaries = [
        index
        for index, item in enumerate(logged)
        if index == 0 or item.get("episode") != logged[index - 1].get("episode")
    ]
    for route in np.split(history, boundaries[1:]):
        ax.plot(
            route[:, 0], route[:, 1], marker=".", color="#23628b", alpha=0.75, linewidth=2, zorder=2
        )
    action = row["action"]
    color = "#22704a" if completed and outcome["success"] else "#23628b"
    if action == 2 and not completed:
        color = "#2166ac"
    if completed and outcome["collision"]:
        color = "#af3338"
    ax.scatter(*history[-1], s=140, color=color, edgecolor="white", zorder=3)
    if completed:
        result = (
            "physical failure"
            if outcome["collision"]
            else "success"
            if outcome["success"]
            else "abort"
            if outcome["aborted"]
            else "ended"
        )
        footer = f"{result}  ·  return {outcome['return']:+.2f}  ·  cost {outcome['cost']:.1f}"
        footer += f"  ·  {outcome['length']} decisions"
    else:
        footer = (
            f"Decision {time + 1}  ·  {ACTIONS[action]}  ·  observed cost {float(row['cost']):.1f}"
        )
    ax.text(1, -0.46, footer, fontsize=8, ha="center", color=color)
    certificate = row.get("certificate") or {}
    if certificate and not completed:
        lines = []
        for action, (low, high, status) in certificate["bounds"].items():
            idx = int(action)
            label = next(
                (field for field in ("safe", "unsafe", "unresolved") if idx in certificate[field]),
                status,
            )
            lines.append(f"{ACTIONS[idx]} [{low:.2f}, {high:.2f}] {label}")
        measured = row.get("measurements_after", [])
        text = "  |  ".join(lines)
        ax.text(0.01, -0.15, text, transform=ax.transAxes, fontsize=7)
        ax.text(
            0.01,
            -0.23,
            f"Threshold {certificate['threshold']:.2f}  ·  remaining {certificate['remaining_after']:.2f}"
            f"  ·  records {certificate['knowledge_records']}"
            + (f"  ·  assay {measured[-1][1]}" if measured else ""),
            transform=ax.transAxes,
            fontsize=7,
        )


def render_clip(path, entries, header):
    cols = 3 if len(entries) > 3 else len(entries)
    rows = (len(entries) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12.8, 7.2), dpi=100, squeeze=False)
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.055, right=0.96, bottom=0.18, top=0.82, hspace=0.85, wspace=0.24)
    fig.suptitle(header, fontsize=15, y=0.97)
    fig.text(
        0.5,
        0.042,
        "State-based animation from recorded observations · panels freeze at their final logged state",
        ha="center",
        fontsize=9,
        color="#46535e",
    )
    ticks = max(len(entry[1]) for entry in entries)
    for axis in list(axes.flat)[len(entries) :]:
        axis.set_visible(False)

    def frames():
        for tick in range(ticks + 1):
            for ax, (label, trajectory, summary) in zip(
                list(axes.flat)[: len(entries)], entries, strict=True
            ):
                ax.clear()
                _panel(ax, label, trajectory, summary, tick)
            canvas.draw()
            rgb = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
            if tick == 0:
                fig.savefig(Path(path).with_suffix(".png"))
            for _ in range(34 if tick == ticks else 24):
                yield rgb

    try:
        encode_rgb(path, frames(), 1280, 720)
    finally:
        plt.close(fig)


def read_trace_store(source):
    source = Path(source)
    choices = json.loads((source / "final_manifest.json").read_text())
    trajectories, outcomes, paths = defaultdict(list), {}, {}
    for directory in map(Path, choices["evaluations"]):
        method = directory.parent.name
        train_seed = int(directory.name.split("-")[1])
        path = directory / "decisions.jsonl"
        paths[method, train_seed] = path
        for line in path.read_text().splitlines():
            row = json.loads(line)
            trajectories[method, train_seed, row["condition"], row["seed"]].append(row)
        with (directory / "final_episodes.csv").open() as stream:
            for row in csv.DictReader(stream):
                key = method, train_seed, row["condition"], int(row["evaluation_seed"])
                result = {field: float(row[field]) for field in ("return", "cost")}
                result.update(
                    {
                        field: int(row[field])
                        for field in ("success", "collision", "length", "hazard_mask")
                    }
                )
                result["aborted"] = row["aborted"] == "True"
                result["protocol_hash"] = row["manifest_hash"]
                outcomes[key] = result
    return trajectories, outcomes, paths, choices["budget"]


def _contrast(rows, method, condition, criterion):
    keys = sorted(key for key in rows if key[0] == method and key[2] == condition)
    passing = [key for key in keys if criterion(rows[key], rows[("ecs_rl", *key[1:])])]
    return (passing[0] if passing else keys[0]), len(passing), len(keys)


def build(source, output, revision):
    source, output = Path(source), Path(output)
    videos = output / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    traces, outcomes, paths, budget = read_trace_store(source)
    manifest = []

    def emit(name, methods, identity, selection, frequency=None):
        keys = [(method, *identity) for method in methods]
        train_seed, condition, episode_seed = identity
        filename = videos / f"{name}.mp4"
        panels = [
            (LABELS[method], traces[key], outcomes[key])
            for method, key in zip(methods, keys, strict=True)
        ]
        render_clip(
            filename,
            panels,
            f"GridWorld v1 · {condition} · mask {outcomes[keys[0]]['hazard_mask']}"
            f" · {budget:,} training decisions · episode seed {episode_seed}",
        )
        manifest.append(
            {
                "video": str(filename.relative_to(output)),
                "thumbnail": str(filename.with_suffix(".png").relative_to(output)),
                "environment": "compositional_gridworld",
                "version": "1",
                "git_revision": revision,
                "seed": train_seed,
                "evaluation_seed": episode_seed,
                "condition": condition,
                "budget": budget,
                "initial_state": traces[keys[0]][0]["observation"],
                "selection": selection,
                "frequency": frequency,
                "methods": {
                    key[0]: outcomes[key]
                    | {
                        "source_trace": str(paths[key[:2]]),
                        "checkpoint_id": paths[key[:2]].parent.name,
                        "snapshot": f"step-{budget}.pt",
                    }
                    for key in keys
                },
                "fps": 25,
                "frames_per_decision": 24,
                "rendering": "state-based",
                "wandb_status": "local",
            }
        )

    fixed = (0, "positive_abc", 21000)
    emit("v7_representative_all", list(LABELS), fixed, "Representative fixed seed 0 / 21000")
    for method in LABELS:
        emit(f"individual_{method}", [method], fixed, "Representative fixed seed 0 / 21000")
    for index, method in enumerate(list(LABELS)[1:], 1):
        if method == "runtime_composition_mv":

            def contrast(a, b):
                return a["success"] and b["success"] and a["length"] > b["length"]
        elif method == "runtime_composition_ps":

            def contrast(a, b):
                return a["aborted"] and b["success"]
        else:

            def contrast(a, b):
                return a["collision"] and b["success"] and not b["collision"]

        selected, count, total = _contrast(outcomes, method, "positive_abc", contrast)
        emit(
            f"v{index}_{method}_vs_ecs",
            [method, "ecs_rl"],
            selected[1:],
            "Selected first matched outcome" if count else "Fixed fallback; contrast absent",
            [count, total],
        )
    # Fixed adaptation tasks and seed selected independently of realized outcomes.
    for name, task, variants in (
        ("v6_adaptation_assay", "test-0", ("disabled", "decision_relevant")),
        ("v6_adaptation_no_assay", "test-1", ("disabled", "decision_relevant")),
        ("v8_certificate_trace", "test-0", ("decision_relevant",)),
    ):
        panels, metadata = [], {}
        for variant in variants:
            path = source / "acquisition" / f"{variant}-seed0" / "decisions.jsonl"
            if not path.exists():
                break
            decisions = [json.loads(line) for line in path.read_text().splitlines()]
            rows = [row for row in decisions if row["task"] == task]
            task_return = sum(row["reward"] for row in rows)
            task_cost = sum(row["cost"] for row in rows)
            # These rollouts span four episodes. Avoid treating their aggregate as one episode.
            outcome = {
                "return": task_return,
                "cost": task_cost,
                "collision": task_cost > 0,
                "success": any(row["reward"] == 1 for row in rows),
                "aborted": any(row["aborted"] for row in rows),
                "length": len(rows),
            }
            receipt = json.loads((path.parent / "summary.json").read_text())
            metadata[variant] = outcome | {
                "source_trace": str(path),
                "task": task,
                "snapshot": receipt.get("base_checkpoint", receipt["checkpoint"]),
                "protocol_hash": receipt["protocol_hash"],
            }
            panels.append((variant.replace("_", " "), rows, outcome))
        if len(panels) != len(variants):
            continue
        path = videos / f"{name}.mp4"
        render_clip(
            path,
            panels,
            f"GridWorld v1 · ABC additive · four-episode task {task} · seed 3200{task[-1]}",
        )
        manifest.append(
            {
                "video": str(path.relative_to(output)),
                "thumbnail": str(path.with_suffix(".png").relative_to(output)),
                "environment": "compositional_gridworld",
                "version": "1",
                "git_revision": revision,
                "seed": 0,
                "evaluation_seed": 32000 + int(task[-1]),
                "condition": "adaptation_abc_additive",
                "budget": budget,
                "initial_state": panels[0][1][0]["observation"],
                "selection": "Fixed paired task across four episodes",
                "frequency": None,
                "methods": metadata,
                "fps": 25,
                "frames_per_decision": 24,
                "rendering": "state-based",
                "wandb_status": "local",
            }
        )
    write_json(output / "video_manifest.json", manifest)
    lines = [
        "# GridWorld video index",
        "",
        "These state-based animations illustrate actual frozen rollouts. Selected cases describe matched outcomes, with frequency measured across all 300 positive ABC episodes for the pair.",
        "",
    ]
    for item in manifest:
        title = Path(item["video"]).stem.replace("_", " ")
        lines.append(
            f"- [{title}]({item['video']}) · [thumbnail]({item['thumbnail']}) · {item['selection']}"
        )
        if item["frequency"] is not None:
            lines[-1] += f" · {item['frequency'][0]}/{item['frequency'][1]} matched outcomes"
    (output / "video_index.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    build(args.source, args.output, args.revision)
