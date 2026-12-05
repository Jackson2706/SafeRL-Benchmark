"""Thin wrapper: python scripts/bcsi_run.py --config <yaml> [--dry-run|--print-config|--execute] [k=v ...]
Dry run is the default. See docs/RUN_GUIDE.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsi.experiments.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
