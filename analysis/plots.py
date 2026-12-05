import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from saferl.analysis.results import aggregate

METRICS = {
    "mean_return": "Mean episode return",
    "mean_cost": "Mean episode safety cost",
    "mean_violation": "Constraint violation rate",
    "cumulative_training_cost": "Cumulative training cost",
    "cost_cvar": "Upper-tail episode cost (CVaR)",
}


def save_figure(figure, path):
    for extension in ("png", "pdf", "svg"):
        figure.savefig(path.with_suffix(f".{extension}"), dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot(root, benchmark, smoothing=1, bootstrap=2000):
    if smoothing < 1:
        raise ValueError("Smoothing window must be positive")
    curves, output = aggregate(root, benchmark, bootstrap)
    for (protocol, environment), data in curves.groupby(["protocol_hash", "environment"]):
        directory = output / f"{environment}-{protocol[:12]}"
        directory.mkdir(exist_ok=True)
        for metric, label in METRICS.items():
            selected = data[data["metric"] == metric]
            if selected.empty:
                continue
            figure, axis = plt.subplots(figsize=(6, 3.8), layout="constrained")
            for (method, scenario), group in selected.groupby(["method", "scenario"]):
                group = group.sort_values("step")
                steps = group["step"].to_numpy(dtype=float)
                mean = group["mean"].rolling(smoothing, min_periods=1).mean()
                (line,) = axis.plot(steps, mean, label=f"{method} / {scenario}")
                if smoothing == 1:
                    axis.fill_between(
                        steps,
                        group["ci_low"].to_numpy(dtype=float),
                        group["ci_high"].to_numpy(dtype=float),
                        alpha=0.18,
                        color=line.get_color(),
                    )
            if metric == "mean_cost":
                axis.axhline(
                    selected["cost_limit"].iloc[0],
                    linestyle="--",
                    color="black",
                    label="Episode cost limit",
                )
            axis.set(xlabel="Training interactions", ylabel=label)
            axis.grid(alpha=0.2)
            axis.legend(frameon=False, fontsize=8)
            save_figure(figure, directory / metric)

        final = data.sort_values("step").groupby(["method", "scenario", "metric"]).tail(1)
        final = final[final["step"] == data["step"].max()]
        points = final.pivot(index=["method", "scenario"], columns="metric", values="mean")
        if {"mean_cost", "mean_return"} <= set(points):
            figure, axis = plt.subplots(figsize=(6, 3.8), layout="constrained")
            for (method, scenario), point in points.iterrows():
                axis.scatter(
                    point["mean_cost"], point["mean_return"], label=f"{method} / {scenario}"
                )
            axis.axvline(data["cost_limit"].iloc[0], linestyle="--", color="black")
            axis.set(xlabel="Mean episode safety cost", ylabel="Mean episode return")
            axis.legend(frameon=False, fontsize=8)
            save_figure(figure, directory / "performance_safety")
    return output
