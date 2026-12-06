"""Public topology and labels for the finite compositional benchmark."""

ADVANCE, CROSS, PROBE, STOP = range(4)
START, DETOUR, DELIVERY, SHORTCUT, FAILURE = range(5)
GOALS = (DELIVERY, SHORTCUT)
GOAL, RESTRICTED, TRANSIT = 1, 2, 4
LABELS = (0, TRANSIT, GOAL, GOAL | RESTRICTED, 0)
