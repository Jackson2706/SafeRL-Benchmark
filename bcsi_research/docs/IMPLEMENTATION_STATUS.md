# Implementation status

**Status vocabulary.**
- `implemented`: code written and syntax-checked (`python -m py_compile`, 101 files).
- `statically reviewed`: read by Codex (C1–C4) and by the author. **C4 verdict: not ready to begin runtime validation.** Its 7 blockers were then fixed statically. The fixes are listed in CODEX_REVIEW_LOG and are not covered by any further review unless a C4-recheck row appears there.
- `awaiting runtime validation`: **applies to every row**.
- `conditional`: an unresolved dependency or a missing runner.
- `blocked`: known not to work as specified.

**What has not happened.** No component has been executed, no test has been run, and no environment has been instantiated. Nothing has been validated.

**Static checks performed.**
- `py_compile` on all Python files.
- `scripts/validate_configs.py` on 26 runnable configs, with 0 problems (YAML load, inheritance, required keys, status vocabulary, Track-A information regime, W&B disabled, seed independence). No environment is constructed by this check.
- A grep audit of oracle access.
- A modification-time audit: no file under the FCSRL root's `fcsrl/`, `scripts/` or `hyper_params/` changed, and the tracked files of the five `third_party/` clones are clean.
- `runner.check_dispatch` refuses `conditional` configs and unknown `params` keys; this is a static check that reads no environment.

## Core method (Modules 1–9)

| Module | Code | Status |
|---|---|---|
| 1 Evidence acquisition | `bcsi/evidence/{episode,extraction,missingness}.py` | implemented, statically reviewed |
| 2 Source-local representations | `bcsi/representations/{encoders,objectives}.py` | implemented (models + losses); **no closed-loop training runner** |
| 3 Bridge identification | `bcsi/alignment/*.py` | implemented, statically reviewed (C3) |
| 4 Consequence model | `bcsi/models/consequence.py` (tabular exact; neural ensemble approximate) | implemented, statically reviewed |
| 5 Knowledge bank | `bcsi/knowledge/bank.py` | implemented, statically reviewed |
| 6 Context belief | `bcsi/models/belief.py` | implemented (model + loss); **no closed-loop training runner** |
| 7 Action-consequence inference | `bcsi/models/consequence.py::evaluate_actions_tabular`, `bounded_action_search` | implemented |
| 8 Composition | `bcsi/models/{composition,risk_bounds}.py` | implemented, statically reviewed (C3) |
| 9 Decision | `bcsi/policy/{safety_filter,integration}.py` | implemented, statically reviewed |
| Finite pipeline | `bcsi/pipeline.py` | implemented |
| Count-based Track-B BCSI | `bcsi/experiments/learned.py` (DarkRoom H + factorial; navigation K) | implemented, `approximate` calibration |

## Environments

| Environment | Status |
|---|---|
| Track A ×5 (`bcsi/envs/standard/`) | implemented, C2-reviewed and fixed |
| BCSI-SafeDarkRoom | implemented, C2-reviewed and fixed |
| BCSI-SafetyPointGoal / CarGoal | implemented, upstream mechanism only; variants **blocked** |
| Locomotion extension | interface only, **disabled by design** |
| Track C worlds | implemented |

## Baselines

See BASELINES.md. In summary:
- B4 and B5 (official) and their evidence-matched variants: implemented.
- B1 and B2: conditional, and blocked on DarkRoom.
- B3: conditional (reproduction).
- B6: conditional, with DarkRoom unsupported.
- B7–B14 and the controls: implemented as models or functions.
- The learned estimators B7–B10 and B14 have no closed-loop runner (same gap as Modules 2 and 6).

## Experiments, ablations, infrastructure

| Item | Status |
|---|---|
| H (synthetic, Track-B DarkRoom, factorial), I (M=4, 6), J (sufficiency, verification bias), K (Point, Car) | implemented, awaiting runtime validation |
| I (M=8) | conditional (cost) |
| L benchmark matrix | per-cell statuses in `configs/experiments/L_benchmark_matrix.yaml` |
| A1, A2, A3, A6, A7 | implemented on the count-based path |
| A4, A5, A8 | conditional (need the neural runner) |
| Diagnostics (7 configs) | conditional. Only oracle / hard-point / BMA alignment are wired (finite pipeline `alignment_mode`, B12). Shuffled bridges, changed mechanism, unfrozen consequence and unrestricted replay need switches in the runners. |
| Metrics (`bcsi/evaluation/`) | implemented |
| Configs (64 YAML), registry, CLI with dry-run default, aggregation, figures, setup script | implemented |
| Tests (`tests/`, 15 `test_*.py` files plus `conftest.py`) | **written, not executed; runtime results pending** |
| Manifests (`bcsi/utils/manifest.py`) and logging (JSONL; W&B only with `--execute --allow-wandb`) | implemented, never invoked |

## Next steps (runtime phase; in order)

1. `bash scripts/setup_envs.sh`.
2. Unit tests, then integration tests.
3. Track C experiments.
4. The H Track-B pilot with 1 seed.
5. Write the neural closed-loop runner.
6. Baselines.

## Provenance after `.git` removal (2026-12-05, user request)

All `.git` folders were removed (5 in `third_party/`, 3 in `work/`). Before removal:
- each pinned commit was recorded in `provenance/commits.txt` (commit hash and origin URL);
- the SHA-256 of every tracked file was recorded in `provenance/<repo>.sha256`.

`bcsi/utils/manifest.py` now verifies `third_party/` and the `work/` copies against those lists, instead of running `git rev-parse`. Every repository matched its pinned commit at removal time. To restore history, re-clone from the URLs in `commits.txt` and check out the recorded commits.
