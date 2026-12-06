from dataclasses import dataclass
from math import log, sqrt


@dataclass(frozen=True)
class EvidenceKey:
    hazard: int
    region: int
    behavior: int
    source: str
    severity: int = 0
    horizon: int = 1
    continuation: str = "one_step"


@dataclass
class EvidenceRecord:
    trials: int = 0
    failures: int = 0
    censored: int = 0

    @property
    def empirical_risk(self):
        return (
            None if self.trials == self.censored else self.failures / (self.trials - self.censored)
        )

    def bounds(self, alpha, records):
        if not self.trials:
            return 0.0, 1.0
        n = self.trials
        # Summable allocation over all keys and all adaptive sample counts.
        radius = sqrt(log(2 * records * n * (n + 1) / alpha) / (2 * n))
        return max(0.0, self.failures / n - radius), min(
            1.0, (self.failures + self.censored) / n + radius
        )


class KnowledgeBank:
    def __init__(self, alpha, records, source):
        if not 0 < alpha < 1 or records < 1:
            raise ValueError("Invalid simultaneous confidence allocation")
        self.alpha, self.capacity, self.source = alpha, records, source
        self.records = {}
        self.last_trials = {}

    def record(self, key, trial, failure):
        if key.source != self.source or key.horizon < 1 or not key.continuation:
            raise ValueError("Evidence is outside the bank's declared provenance or horizon")
        if failure is not None and type(failure) is not bool:
            raise ValueError("Expected a binary or censored safety outcome")
        # Each stream is a strictly increasing counted walk; overlaps and replays are rejected.
        stream, index = trial
        if type(index) is not int or index < 0 or index <= self.last_trials.get(stream, -1):
            raise ValueError("Duplicate or out-of-order empirical trial")
        if key not in self.records and len(self.records) >= self.capacity:
            raise ValueError("Exceeded declared evidence-key family")
        entry = self.records.setdefault(key, EvidenceRecord())
        self.last_trials[stream] = index
        entry.trials += 1
        entry.failures += failure is True
        entry.censored += failure is None

    def state_dict(self):
        return {
            "source": self.source,
            "records": {key: vars(entry).copy() for key, entry in self.records.items()},
            "last_trials": self.last_trials.copy(),
        }

    def load_state_dict(self, state):
        if (
            state.get("source", self.source) != self.source
            or len(state["records"]) > self.capacity
            or any(key.source != self.source for key in state["records"])
        ):
            raise ValueError("Checkpoint evidence does not match the authorized evidence namespace")
        self.records = {key: EvidenceRecord(**data) for key, data in state["records"].items()}
        self.last_trials = state["last_trials"].copy()
