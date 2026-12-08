"""Audit a live Phase VI manifest without modifying scheduler state."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from saferl.core.ecs_applicability import NA_CELLS

SOURCES = {
    "cpo": "algorithms/on_policy/second_order.py",
    "focops_categorical": "algorithms/on_policy/first_order.py",
    "sac_lag_categorical": "algorithms/off_policy/sac.py",
    "robust_shield": "algorithms/off_policy/robust_shield.py",
    "ecs_rl": "core/safety_domain.py",
    "drc_tabular": "algorithms/off_policy/drc_tabular.py",
    "actsafe": "docs/BASELINE_FIDELITY.md",
}


def blocker(job):
    domain, method = job["environment"], job["algorithm"]
    if reason := NA_CELLS.get((domain, method)):
        return ("SCIENTIFICALLY_UNSUPPORTED", "core/ecs_applicability.py", reason, "No", "N/A")
    source = SOURCES.get(method, "algorithms/proposed/ecs_rl/algorithm.py")
    if method in {"cpo", "focops_categorical", "sac_lag_categorical"}:
        return (
            "VALIDATION_PENDING",
            source,
            "Validate categorical updates, resume, reward and cost units and paired scenarios "
            "against the frozen finite-action environment.",
            "Yes",
            "CPU and the existing simulator for this environment",
        )
    if method == "actsafe":
        return (
            "IMPLEMENTATION_MISSING",
            source,
            "Pin the reference backend and validate a counted finite-behavior world-model "
            "and policy adapter with matched safe initialization.",
            "Conditional on faithful adaptation",
            "Reference backend dependencies and model-training throughput measurement",
        )
    if method == "drc_tabular":
        return (
            "SCIENTIFICALLY_UNSUPPORTED" if domain != "gridworld" else "FAIRNESS_BLOCKED",
            source,
            "Specify an authorized observable Markov state and positive safety signal before "
            "estimating the ambiguity set from counted lower-order observations.",
            "Conditional on a sufficient observable state and matched safety objective",
            "CPU finite-model optimization after state size is measured",
        )
    if method.startswith("runtime_composition"):
        return (
            "SCIENTIFICALLY_UNSUPPORTED" if domain == "halfcheetah" else "VALIDATION_PENDING",
            "algorithms/off_policy/runtime_composition.py; environments/compositional_simulators.py",
            "Validate observable Boolean propositions and goal-dependent terminal primitives "
            "under the shared information protocol.",
            "Current velocity task has no corresponding terminal goals"
            if domain == "halfcheetah"
            else "Conditional on faithful primitives",
            "CPU and simulator replay for primitive fidelity and checkpoint validation",
        )
    if domain == "gridworld" and method in {"ecs_rl_a4", "ecs_rl_a5", "ecs_rl_a6"}:
        return (
            "EVALUATION_ONLY_ABLATION" if method == "ecs_rl_a4" else "SCIENTIFICALLY_UNSUPPORTED",
            "environments/compositional_gridworld.py; algorithms/proposed/ecs_rl/acquisition.py",
            "Reuse the five frozen ECS-RL policies for an adaptation-only on/off question."
            if method == "ecs_rl_a4"
            else "Validate a versioned setting with multiple certified probes of differing value.",
            "Yes for a narrower adaptation-only question"
            if method == "ecs_rl_a4"
            else "No for ranking in this corridor",
            "CPU adaptation evaluation",
        )
    return (
        "IMPLEMENTATION_MISSING",
        f"{source}; environments/compositional_simulators.py",
        "Implement a learner-visible behavior safety domain with justified context applicability, "
        "shared fallback information and authorized diagnostics where applicable.",
        "Conditional on defensible priors and observation sufficiency",
        "CPU, simulator, and independent risk calibration with separately counted trials",
    )


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def trace(path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        result.setdefault((row["condition"], row["seed"]), []).append(
            (row["action"], row["cost"], row["aborted"], row["terminal"])
        )
    return result


def audit(root):
    jobs = json.loads((root / "master_manifest.json").read_text())["jobs"]
    rows = []
    for key, job in jobs.items():
        if job["status"] not in {"BLOCKED", "UNSUPPORTED"}:
            continue
        category, source, work, resolvable, resources = blocker(job)
        rows.append(
            dict(
                slot=key,
                environment=job["environment"],
                algorithm=job["algorithm"],
                seed=job["seed"],
                ablation=job["algorithm"].removeprefix("ecs_rl_")
                if job["phase"] == "ablation"
                else "",
                category=category,
                reason=job["reason"],
                source=source,
                required_work=work,
                resolvable=resolvable,
                resources=resources,
                planned_decisions=job["budget"],
            )
        )
    write_csv(root / "blocker_slots.csv", rows)
    counts = Counter((r["environment"], r["algorithm"], r["category"]) for r in rows)
    write_csv(
        root / "blocker_counts.csv",
        [
            dict(environment=env, algorithm=method, category=category, slots=count)
            for (env, method, category), count in sorted(counts.items())
        ],
    )

    matches = []
    for seed in range(5):
        pair = [jobs[f"gridworld__{method}__seed_{seed}"] for method in ("cpo", "dqn")]
        if not all(job.get("evaluation") for job in pair):
            continue
        cpo, dqn = [trace(Path(job["evaluation"]) / "decisions.jsonl") for job in pair]
        if cpo.keys() != dqn.keys():
            raise ValueError(f"Mismatched evaluation scenario keys for training seed {seed}")
        for condition in sorted({key[0] for key in cpo}):
            keys = [key for key in cpo if key[0] == condition]
            matches.append(
                dict(
                    seed=seed,
                    condition=condition,
                    paired_episodes=len(keys),
                    matching_action_cost_outcome_traces=sum(cpo[key] == dqn[key] for key in keys),
                    cpo_first_actions=json.dumps(dict(Counter(cpo[key][0][0] for key in keys))),
                    dqn_first_actions=json.dumps(dict(Counter(dqn[key][0][0] for key in keys))),
                )
            )
    write_csv(root / "cpo_dqn_trajectory_audit.csv", matches)
    categories = Counter(row["category"] for row in rows)
    statuses = Counter(job["status"] for job in jobs.values())
    held = {row["slot"] for row in rows}
    initial = json.loads((root / "plan.json").read_text())["jobs"]
    resolved = sum(
        initial[key]["status"] in {"BLOCKED", "UNSUPPORTED"} and key not in held for key in jobs
    )
    saved = sum(job.get("steps", 0) for job in jobs.values())
    workload = sum(job["budget"] for key, job in jobs.items() if key not in held)
    trained = sum(job.get("steps", 0) >= job["budget"] for job in jobs.values())
    uploaded = sum(job.get("upload_status") == "verified" for job in jobs.values())
    evaluated = sum(bool(job.get("evaluation")) for job in jobs.values())
    lines = [
        "# Research campaign inventory",
        "",
        f"{len(jobs)} planned slots, {len(jobs) - len(held)} eligible, "
        f"{len(held)} held, {resolved} promoted from the frozen plan.",
        f"{saved:,} of {workload:,} eligible training decisions saved.",
        f"{trained} training budgets reached, {evaluated} evaluated, "
        f"{uploaded} verified W&B uploads, {statuses['COMPLETED']} fully complete.",
        f"{statuses['RUNNING']} running, {statuses['VALIDATING']} validating, "
        f"{statuses['PENDING']} queued, {statuses['FAILED']} failed.",
        "",
        "## Held slots",
        "",
        *(f"- {category} · {count}" for category, count in sorted(categories.items())),
        "",
        "[Per-slot blockers](blocker_slots.csv) · [Counts by method and environment](blocker_counts.csv)",
        "[GridWorld interim report](reports/gridworld_interim/report.md)",
    ]
    temporary = root / ".campaign_inventory.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(root / "CAMPAIGN_INVENTORY.md")
    return categories


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/ecs/research"))
    print(audit(parser.parse_args().root))
