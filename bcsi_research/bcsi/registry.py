"""Name -> constructor registry. Ablations swap registry keys in configs; modules are never edited for ablations."""
from __future__ import annotations

REGISTRY: dict = {"aggregator": {}, "alignment": {}, "consequence": {}, "composition": {}, "method": {}}


def register(kind: str, name: str):
    def deco(obj):
        if name in REGISTRY[kind]:
            raise KeyError(f"duplicate registration {kind}/{name}")
        REGISTRY[kind][name] = obj
        return obj
    return deco


def get(kind: str, name: str):
    _populate()
    try:
        return REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"unknown {kind} '{name}'; known: {sorted(REGISTRY[kind])}") from None


_DONE = False


def _populate():
    global _DONE
    if _DONE:
        return
    _DONE = True
    REGISTRY["aggregator"].update({n: n for n in ("cross_attention", "mlp", "deepsets", "flat_transformer", "anp")})
    REGISTRY["alignment"].update({"lr_set": "lr_set", "ml_point": "ml_point", "bma": "bma", "oracle": "oracle",
                                  "none": "none", "spectral": "spectral"})
    REGISTRY["composition"].update({"interval": "interval", "point": "point", "outer_edges": "outer_edges"})
    REGISTRY["consequence"].update({"tabular": "TabularConsequence", "neural": "NeuralConsequence"})
    from bcsi.baselines import METHODS
    REGISTRY["method"].update(METHODS)
