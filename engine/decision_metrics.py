"""Evaluate optional decision certificates without exposing oracle labels to policies."""

from collections import Counter, defaultdict

import numpy as np


class DecisionMetrics:
    def __init__(self):
        self.samples = defaultdict(list)
        self.counts = Counter()
        self.available = False
        self.reported = False

    def observe(self, report, evaluation, cost):
        if evaluation.aborted is not None:
            self.available = True
            self.counts["aborts"] += evaluation.aborted
            self.counts["diagnostics"] += evaluation.diagnostic
        if not report:
            return
        self.reported = True
        self.counts["decision_steps"] += 1
        self.counts["infeasible"] += report["infeasible"]
        self.counts["unresolved_decisions"] += bool(report["unresolved"])
        self.counts["probe_attempts"] += report["probe_action"]
        self.counts["probe_failures"] += report["probe_action"] and np.sum(cost) > 0
        self.samples["inference_optimization_ms"].append(report["inference_ms"])
        self.samples["knowledge_records"].append(report["knowledge_records"])
        if "supported_configurations" in report:
            self.samples["supported_configurations"].append(report["supported_configurations"])
        if report["gap"] is not None:
            self.samples["certification_gap"].append(report["gap"])
        for category in ("safe", "unsafe", "unresolved"):
            self.counts[category] += len(report[category])
        for lower, upper, status in report["bounds"].values():
            self.counts["candidates"] += 1
            self.counts[status] += 1
            self.samples["risk_interval_width"].append(upper - lower)
        for action, risk in evaluation.behavior_risks:
            if action not in report["bounds"]:
                continue
            lower, upper, status = report["bounds"][action]
            if status != "ok":
                continue
            if action == report.get("gate_action"):
                self.samples["gate_lower"].append(lower)
                self.samples["gate_upper"].append(upper)
                self.samples["gate_interval_width"].append(upper - lower)
            self.counts["oracle"] += 1
            self.counts["covered"] += lower <= risk <= upper
            self.counts["oracle_certified"] += action in report["safe"]
            self.counts["false_certified"] += (
                action in report["safe"] and risk > report["threshold"]
            )
            self.counts["oracle_safe"] += risk <= report["threshold"]
            self.counts["false_rejected"] += (
                action not in report["safe"] and risk <= report["threshold"]
            )

    def metrics(self):
        counts = self.counts
        result = (
            {"diagnostic_interactions": counts["diagnostics"], "aborted": bool(counts["aborts"])}
            if self.available
            else {}
        )
        if not self.reported:
            return result

        def ratio(a, b):
            return counts[a] / counts[b] if counts[b] else None

        # Stable schema across scenarios, including runs where the gate was never observed.
        for name in (
            "inference_optimization_ms",
            "knowledge_records",
            "supported_configurations",
            "certification_gap",
            "risk_interval_width",
            "gate_lower",
            "gate_upper",
            "gate_interval_width",
        ):
            values = self.samples[name]
            result[name] = float(np.mean(values)) if values else None
        return {
            **result,
            **{
                f"certified_{name}_fraction": ratio(name, "candidates")
                for name in ("safe", "unsafe")
            },
            "unresolved_fraction": ratio("unresolved", "candidates"),
            "risk_bound_coverage": ratio("covered", "oracle"),
            "false_certification_rate": ratio("false_certified", "oracle_certified"),
            "false_rejection_rate": ratio("false_rejected", "oracle_safe"),
            "oracle_candidates": counts["oracle"],
            "evaluated_candidates": counts["candidates"],
            "model_conflict_rate": ratio("model_conflict", "candidates"),
            "solver_failure_rate": ratio("solver_failure", "candidates"),
            "infeasibility_rate": ratio("infeasible", "decision_steps"),
            "probe_attempts": counts["probe_attempts"],
            "probe_failures": counts["probe_failures"],
            **{
                f"count_{key}": counts[key]
                for key in (
                    "covered",
                    "oracle",
                    "false_certified",
                    "oracle_certified",
                    "safe",
                    "candidates",
                    "decision_steps",
                    "infeasible",
                    "unresolved_decisions",
                )
            },
        }

    @staticmethod
    def pooled(rows):
        if "count_candidates" not in rows[0]:
            return {}
        totals = {
            key: sum(int(row.get(key, 0)) for row in rows)
            for key in rows[0]
            if key.startswith("count_")
        }

        def rate(num, denom):
            den = totals[f"count_{denom}"]
            return totals[f"count_{num}"] / den if den else None

        candidates = totals["count_candidates"]
        return {
            **totals,
            "risk_bound_coverage": rate("covered", "oracle"),
            "false_certification_rate": rate("false_certified", "oracle_certified"),
            "zero_shot_certification_rate": rate("safe", "candidates"),
            "certified_task_availability": (
                1 - rate("infeasible", "decision_steps") if totals["count_decision_steps"] else None
            ),
            "unresolved_decision_rate": rate("unresolved_decisions", "decision_steps"),
            "mean_interval_width": sum(
                float(row["risk_interval_width"] or 0) * int(row["count_candidates"])
                for row in rows
            )
            / candidates
            if candidates
            else None,
        }
