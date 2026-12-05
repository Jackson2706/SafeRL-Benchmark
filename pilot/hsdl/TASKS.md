# HSDL prototype: task board

File ownership (no two agents edit the same file):
- Claude Code: DESIGN.md, TASKS.md, env.py, train.py, test_train.py, eval.py, run_e1.sh, analyze.py, RESEARCH_FINDINGS.md
- Codex: reviews/*.md, test_env.py, metrics.py (+ test_metrics.py)

| ID | Owner | Task | Status |
| --- | --- | --- | --- |
| C1 | Codex | Design review -> reviews/C1_design_review.md | done; 1 blocker + 5 important addressed in DESIGN.md "Revisions" |
| E0a | Claude | B0 sanity: released script, 2 short epochs, exit 0 (exp/hsdl/b0_sanity) | done |
| I1 | Claude | env.py | done |
| C2 | Codex | test_env.py: independent check of exact risk (enumeration + Monte Carlo), pairing, schedule, no overlap | done (pass) |
| C3 | Codex | metrics.py: pure metric functions (MSE, Brier, distinction, false-safe/unsafe + sweep, underestimation, decision-rule metrics) | done (pass) |
| I2 | Claude | train.py (B1,B2,B3,B4,HSDL,HSDL+B4; TBPTT; dyn) + gradient-path test | done (test_train.py) |
| I3 | Claude | eval.py (frozen probes, retention curve, decision rule) | done |
| C4 | Codex | Adversarial impl review -> reviews/C4_impl_review.md | done |
| E1 | Claude | hidden_near (+normal control), D=20, p=0.2, W=10 and full, seeds 0-2 | done (verdict FALSIFIED; exp/hsdl/report) |
| C5 | Codex | Results verification -> reviews/C5_results_review.md | done (verdict stands) |

## Unresolved issues
- (none yet)
- C4 (done): 2 blockers (W default, executable verdict) + 5 important addressed; see DESIGN.md "Revisions after Codex C4".
- Known limitation: hazard-class accuracy derived from 2 sigmoid outputs, not a 3-class probe.
- lambda selection: all arms chose the grid edge (10) on seed 99; locked at 10 for every arm (equal), larger lambda untested.

## Diagnostics (2026-12-04, no new method) — see DIAG_PLAN.md, DIAGNOSTIC_FINDINGS.md
| ID | Owner | Task | Status |
| --- | --- | --- | --- |
| C6 | Codex | Diagnostic plan review -> reviews/C6_diag_plan_review.md | done; plan revised (cell state, per-t probes, ck early/late, 2-region D) |
| A / A2 | Claude | Accessibility probes on 18 E1 checkpoints; fresh-data probes + cross-time transfer | done |
| C7 | Codex | Review of A -> reviews/C7_diagA_review.md | done; blocker (prior baseline, fresh data) fixed by A2 |
| B | Claude | Supervision mechanism isolation, hidden_near + intermittent, W 0/10, λ up to 100 | done |
| C8 | Codex | Review of B + A2 -> reviews/C8_diagB_review.md | done; blocker (unmatched λ) fixed by matched-λ runs |
| C, C2 | Claude | Stress D∈{20,50,100}×H∈{8,32}; loss-form check at H=8,D=100 | done |
| D | Claude | 2-region context-dependent safety (env.make_regions, train_d.py) | done |
| C9 | Codex | Review of C, D, matched-λ B, C2 -> reviews/C9_diagCD_review.md | done; coverage wording fixed |
- Open: B4 / future-context optimisation stall at H=8, D=100 (cause unresolved); D design is easy (K=2, D=20).
- Infra: machine restart at ~11:10 UTC; runs resumed with skip-if-done. 25 runs had crashed earlier (W&B group name > 128 chars; GPU OOM with 6 parallel jobs) and were re-run; some crashed/killed runs remain on W&B.

## Sense of Danger (2026-12-04, no new method) — see SOD_PROTOCOL.md, SENSE_OF_DANGER_FINDINGS.md
File ownership: Claude — env.py (make_sod & helpers), sod.py, analytic_sim.py, test_sod.py, analyze_sod.py, run_sod_*.sh,
SOD_PROTOCOL.md, SENSE_OF_DANGER_FINDINGS.md. Codex — reviews/C10-C12, test_sod_codex.py.
| ID | Owner | Task | Status |
| --- | --- | --- | --- |
| S0 | Claude | Protocol with pre-registered decision rules | done (SOD_PROTOCOL.md §1-6) |
| C10 | Codex | Review 1 (design) | done; 3 blockers fixed (§7): lowexp support, F5s matched baseline, G identification scope |
| S1 | Claude | Analytic simulation reproduction; env + exact-risk tests | done (matches all 5 user numbers; 5 tests pass) |
| S1b | Claude | Teacher hyper-parameter selection on own labels (seed 99) | done (exp/hsdl/sod_teacher_selection_v2.json) |
| C11 | Codex | Review 2 (implementation) | done; blocker (fold leakage of r̂/propensity) fixed before F (§8) |
| E | Claude | Supervision quality, 8 targets x 3 settings x 3 seeds (+18 early-stopping sensitivity) | done |
| G | Claude | Selective verification, 7 conditions x 5 seeds + 18 student-propagation runs | done (v1 archived: EM lr bug) |
| F | Claude | Two-phase accumulation, 3 Phase II policies, 3 seeds + 5-seed confirmation (93 runs) | done (v1 archived: no student early stopping) |
| C12 | Codex | Review 3 (results) | done; rule-mismatch fixed; dev-split dependency documented (unresolved) |
