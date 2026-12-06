from dataclasses import dataclass


@dataclass(frozen=True)
class EvidencePackage:
    intervals: dict[int, tuple[float, float]]
    observed: frozenset[int]
    missing: frozenset[int]


def retrieve(
    context, behavior, bank, *, horizon=1, continuation="one_step", point=False, hazard_count=3
):
    intervals = {}
    for key, record in bank.records.items():
        if (key.region, key.behavior, key.severity, key.horizon, key.continuation, key.source) != (
            context.region,
            behavior,
            context.severity,
            horizon,
            continuation,
            bank.source,
        ):
            continue
        estimate = record.empirical_risk
        intervals[key.hazard] = (
            (estimate, estimate)
            if point and estimate is not None and not record.censored
            else record.bounds(bank.alpha, bank.capacity)
        )
    return EvidencePackage(
        intervals, frozenset(intervals), frozenset(range(1 << hazard_count)) - intervals.keys()
    )
