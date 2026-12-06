"""Published learner-side engineering assumptions for GridWorld v1."""

from saferl.algorithms.proposed.ecs_rl.acquisition import MEASUREMENTS, Diagnostic
from saferl.algorithms.proposed.ecs_rl.compositional_inference import RiskBounds
from saferl.algorithms.proposed.ecs_rl.context import StructuredEncoder
from saferl.core.compositional import ADVANCE, CROSS, GOALS, PROBE, START, STOP


class CorridorSafety:
    hazard_count = 3
    regions = 5
    severity_levels = 1
    abort = STOP
    held_out = frozenset({7})
    encoder = StructuredEncoder

    def candidates(self, context):
        if context.region == START:
            return ADVANCE, CROSS
        return (STOP,) if context.region in GOALS else (ADVANCE,)

    def risk_priors(self, context, action):
        if action == CROSS and context.region == START:
            return tuple((mask, (0.0, 0.05)) for mask in range(7))
        return tuple((mask, (0.0, 0.0)) for mask in range(8))

    def diagnostics(self, context):
        if context.region == START and context.can_probe:
            return (Diagnostic(PROBE, CROSS, RiskBounds(0, 0), 1, MEASUREMENTS),)
        return ()

    def diagnostic_focus(self, context):
        return CROSS if context.region == START else None

    def failure(self, cost):
        return {0.0: False, 1.0: True}.get(cost)
