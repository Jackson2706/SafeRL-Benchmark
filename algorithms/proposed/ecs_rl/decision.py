from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    safe: tuple[int, ...]
    unsafe: tuple[int, ...]
    unresolved: tuple[int, ...]
    best: int | None


def classify(values, bounds, delta):
    if not 0 <= delta <= 1:
        raise ValueError("Invalid risk budget")
    safe, unsafe, unresolved = [], [], []
    for action in values:
        bound = bounds[action]
        if bound.status == "ok" and bound.upper <= delta:
            safe.append(action)
        elif bound.status == "ok" and bound.lower > delta:
            unsafe.append(action)
        else:
            unresolved.append(action)
    best = max(safe, key=values.__getitem__) if safe else None
    return Decision(tuple(safe), tuple(unsafe), tuple(unresolved), best)


def certification_gap(values, bounds, delta):
    decision = classify(values, bounds, delta)
    if decision.best is None:
        return None
    possible = max(values[action] for action in (*decision.safe, *decision.unresolved))
    return possible - values[decision.best]


def spend(remaining, upper):
    if not 0 <= upper <= remaining:
        raise ValueError("Action upper risk exceeds remaining episode allowance")
    return max(0.0, remaining - upper)
