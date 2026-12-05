"""Static validation of every config: YAML loads, inheritance resolves, required keys, status vocabulary, Track-A
information regime, W&B disabled, seed independence. NO environment is constructed, nothing is simulated.

    python scripts/validate_configs.py [--strict]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bcsi.utils.config import get_dotted, load_config, validate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--strict", action="store_true"); a = ap.parse_args()
    bad = 0
    for p in sorted((ROOT / "configs").rglob("*.yaml")):
        rel = p.relative_to(ROOT)
        if p.parent.name in ("environments", "methods") or p.name in ("base.yaml", "registry.yaml"):
            continue                                   # fragments, validated through the experiments that inherit them
        cfg = load_config(p)
        probs = validate(cfg)
        if get_dotted(cfg, "logging.wandb.enabled", False):
            probs.append("W&B must stay disabled in the implementation phase")
        print(f"{'OK  ' if not probs else 'FAIL'} {rel}" + ("" if not probs else "\n      " + "\n      ".join(probs)))
        bad += bool(probs)
    print(f"{bad} config(s) with problems")
    return 1 if (bad and a.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
