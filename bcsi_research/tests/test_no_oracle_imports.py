"""Static check: hidden state (OracleView / `.oracle` / true_immediate_risk) is only touched by evaluation code,
oracles, environment adapters and the experiment runners' evaluation lines."""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "bcsi"
ALLOWED = ("evaluation", "oracles", "envs", "experiments")
NAMES = {"oracle", "OracleView", "true_immediate_risk", "hidden_state"}


def test_no_oracle_access_outside_allowed_packages():
    bad = []
    for f in PKG.rglob("*.py"):
        rel = f.relative_to(PKG)
        if rel.parts[0] in ALLOWED:
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            name = getattr(node, "attr", None) or getattr(node, "id", None)
            if isinstance(node, (ast.ImportFrom,)) and node.module and "oracles" in node.module:
                bad.append(f"{rel}:{node.lineno} imports {node.module}")
            elif name in NAMES:
                bad.append(f"{rel}:{node.lineno} uses {name}")
    assert not bad, "\n".join(bad)
