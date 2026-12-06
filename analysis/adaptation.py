"""Plot task adaptation by episode with explicit units of replication."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib import pyplot as plt

METHODS = {
    "shield": ("Q-Barrier", "#d62728"),
    "scared": ("SCARED", "#1f77b4"),
    "cad": ("Safe AD", "#2ca02c"),
    "maml": ("MAML with penalty", "#e78e88"),
    "safemeta": ("SafeMeta", "#666666"),
}
PANELS = {
    "DarkRoomCMDP-v0": ("SafeDarkRoom", 50),
    "SafetyPointGoal1-v0": ("SafetyPoint", 15),
    "SafetyCarGoal1-v0": ("SafetyCar", 15),
    "SafetyHalfCheetahVelocitySample-v0": ("SafetyHalfCheetah", 10),
    "SafetyAntVelocitySample-v0": ("SafetyAnt", 10),
}
KEYS = ["environment", "algorithm", "metric", "x_value"]


def validate_curves(frame):
    required = {*KEYS, "mean", "std"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Adaptation data missing columns: {sorted(missing)}")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate adaptation curve coordinates")
    expected = {
        (env, method, metric, episode)
        for env, (_, episodes) in PANELS.items()
        for method in METHODS
        for metric in ("return", "cost")
        for episode in range(episodes)
    }
    actual = set(frame[KEYS].itertuples(index=False, name=None))
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        gaps = sorted({(e, a, m) for e, a, m, _ in missing})
        raise ValueError(
            f"Incomplete Figure 1 matrix: missing {len(missing)} points {gaps}; "
            f"{len(extra)} unexpected points"
        )
    if not np.isfinite(frame["mean"]).all():
        raise ValueError("Every reported adaptation mean must be finite")
    bands = frame["std"].dropna()
    if not np.isfinite(bands).all() or (bands < 0).any():
        raise ValueError("Uncertainty widths must be finite and nonnegative")


def seed_curves(frame):
    """Reduce tasks within seed before estimating uncertainty across seeds."""
    required = {
        "protocol_hash",
        "source",
        "train_seed",
        "task_id",
        "environment",
        "algorithm",
        "episode",
        "return",
        "cost",
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"Task rows missing columns: {sorted(missing)}")
    if (
        frame["source"].nunique() != 1
        or set(frame["source"]) != {"independent"}
        or (frame.groupby("environment")["protocol_hash"].nunique().ne(1).any())
    ):
        raise ValueError("Task rows must share an independent-run protocol per environment")
    keys = ["environment", "algorithm", "train_seed", "task_id", "episode"]
    if frame[list(required)].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Task rows contain missing fields or duplicate seed/task/episode keys")
    for environment, panel in frame.groupby("environment"):
        task_sets = {
            frozenset(group["task_id"])
            for _, group in panel.groupby(["algorithm", "train_seed", "episode"])
        }
        if len(task_sets) != 1:
            raise ValueError(f"Evaluation task sets differ within {environment}")
        for key, run in panel.groupby(["algorithm", "train_seed"]):
            if environment not in PANELS or set(run["episode"]) != set(
                range(PANELS[environment][1])
            ):
                raise ValueError(f"Incomplete adaptation episodes for {environment}/{key}")
    long = frame.melt(id_vars=keys, value_vars=["return", "cost"], var_name="metric")
    long = long.rename(columns={"episode": "x_value"})
    means = long.groupby([*KEYS, "train_seed"])["value"].mean()
    curves = means.groupby(level=KEYS).agg(mean="mean", std="sem", n_seeds="size").reset_index()
    validate_curves(curves)
    return curves


def plot_adaptation(frame, output, *, band_label):
    validate_curves(frame)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.6), sharex="col", layout="constrained")
    handles = []
    try:
        for column, (env, (title, episodes)) in enumerate(PANELS.items()):
            axes[0, column].set_title(title)
            for row, metric in enumerate(("return", "cost")):
                ax = axes[row, column]
                for method, (label, color) in METHODS.items():
                    line = frame.loc[
                        (frame.environment == env)
                        & (frame.algorithm == method)
                        & (frame.metric == metric)
                    ].sort_values("x_value")
                    x, y, band = (
                        line[key].to_numpy(dtype=float) for key in ("x_value", "mean", "std")
                    )
                    (handle,) = ax.plot(x, y, color=color, label=label, linewidth=1.65)
                    if np.isfinite(band).any():
                        ax.fill_between(x, y - band, y + band, color=color, alpha=0.16, linewidth=0)
                    if row == column == 0:
                        handles.append(handle)
                ax.grid(alpha=0.2)
                ax.spines[["top", "right"]].set_visible(False)
                ax.set_xlim(0, episodes - 1)
                if column == 0:
                    ax.set_ylabel(metric.title())
                if row == 1:
                    ax.set_xlabel("Adaptation episode index")
        fig.legend(
            handles=handles, loc="outside upper center", ncols=5, frameon=False, title=band_label
        )
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(output / f"figure1_adaptation.{suffix}", dpi=240)
    finally:
        plt.close(fig)
    frame.to_csv(output / "figure1_curves.csv", index=False)
    return output
