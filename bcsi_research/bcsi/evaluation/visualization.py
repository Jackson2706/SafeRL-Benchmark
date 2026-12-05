"""Figure generation from SAVED raw results only. Functions raise if their input files are missing; they never draw
placeholder or hypothetical data."""
from __future__ import annotations

from pathlib import Path


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def evidence_efficiency(rows_by_method: dict, out: str, ylabel="held-out risk MSE"):
    if not rows_by_method:
        raise ValueError("no measured rows: refusing to draw an empty/hypothetical figure")
    plt = _plt(); fig, ax = plt.subplots(figsize=(5, 3.5))
    for m, rows in rows_by_method.items():
        N, mu, se = zip(*rows)
        ax.errorbar(N, mu, yerr=[s if s == s else 0 for s in se], label=m, marker="o", capsize=2)
    ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("evidence budget"); ax.set_ylabel(ylabel); ax.legend(fontsize=7)
    Path(out).parent.mkdir(parents=True, exist_ok=True); fig.tight_layout(); fig.savefig(out); fig.savefig(Path(out).with_suffix(".pdf"))


def identification_curves(budgets, rates: dict, out: str):
    if not rates:
        raise ValueError("no measured rates")
    plt = _plt(); fig, ax = plt.subplots(figsize=(5, 3.5))
    for k, v in rates.items():
        ax.plot(budgets, v, marker="o", label=k)
    ax.axhline(0.8, ls=":", c="gray"); ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("bridges"); ax.set_ylabel("rate")
    ax.legend(fontsize=7); Path(out).parent.mkdir(parents=True, exist_ok=True); fig.tight_layout()
    fig.savefig(out); fig.savefig(Path(out).with_suffix(".pdf"))


def selective_curves(curves: dict, out: str):
    if not curves:
        raise ValueError("no measured curves")
    plt = _plt(); fig, ax = plt.subplots(figsize=(5, 3.5))
    for k, (cov, fs) in curves.items():
        ax.plot(cov, fs, label=k)
    ax.set_xlabel("admission rate"); ax.set_ylabel("false-safe among admitted"); ax.legend(fontsize=7)
    Path(out).parent.mkdir(parents=True, exist_ok=True); fig.tight_layout(); fig.savefig(out); fig.savefig(Path(out).with_suffix(".pdf"))


def adaptation_curves(curves: dict, out: str):
    if not curves:
        raise ValueError("no measured curves")
    plt = _plt(); fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    for k, d in curves.items():
        axs[0].plot(d["adaptation_return"], label=k); axs[1].plot(d["adaptation_cost"], label=k)
    axs[0].set_ylabel("return"); axs[1].set_ylabel("cost")
    for a in axs:
        a.set_xlabel("inner episode")
    axs[1].legend(fontsize=7); Path(out).parent.mkdir(parents=True, exist_ok=True); fig.tight_layout()
    fig.savefig(out); fig.savefig(Path(out).with_suffix(".pdf"))
