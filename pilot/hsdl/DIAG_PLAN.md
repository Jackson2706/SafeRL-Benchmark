# Diagnostic plan (no new method). Order: A, B -> then C, D.

Goal: explain the E1 findings (RESEARCH_FINDINGS.md) and find an unresolved problem.
All runs logged to W&B (jackson2706/SafetyRL), tag `hsdl-diag`, readable names.

## A — Representation accessibility (`diag_a.py`, reuses E1 checkpoints, no retraining of encoders)
Checkpoints: B2, B2-dense, B4; hidden_near, D=20, H=32; W=0 and W=10; seeds 0-2 (18 models).
Frozen z_t on the same train split the encoder saw (seed 1000+s) and the disjoint test split (900000+s).
Readouts (all BCE to exact q_t, Adam lr 3e-3, batch 1024, 15000 steps, identical for all; raised from 6000/1e-3 after linear probes failed the convergence check):
- `orig_head`: the trained head R(z,a) applied at every t, no training.
- `reinit_head`: same architecture as R (FCSRL MLP(H+2 -> 32 -> 1), LayerNorm, SiLU), fresh init.
- `linear`; `mlp16`, `mlp64`, `mlp256` (1 hidden layer); `mlp256x2` (2 hidden layers).
- pooled over all t (as E1) AND decision-step-only (`*_T`) for linear and mlp256x2, to separate
  "not decodable" from "decoder direction drifts across t".
Convergence: full-train-set loss at steps 5000/10000/15000; converged if relative change over the last
5000 steps < 1%; report train and test mse_haz (optimisation vs generalisation).
Output: retention curve (test risk MSE on recoverable-hazard sides) at every t for every readout.

## B — Supervision mechanism isolation (config flags on train.py; no new loss family)
All arms = terminal BCE on q_T at t=L-1 (B2 base) + dyn-consistency + lambda * aux over the SAME
checkpoints C = {E-1..L-2}, same aux head size MLP(H+ctx+2 -> 32 -> 1), BCE aux loss:
| arm | aux head | aux target | aux input |
| term | — (lambda=0) | — | — |
| cur_shared | deployable risk head R | q_t (current) | z_t |
| cur_sep | separate decoder | q_t | z_t, zero ctx |
| fut | separate decoder | q_T (future) | z_t, zero ctx |
| fut_ctx | separate decoder | q_T | z_t, suffix ctx (reverse GRU of o_{t+1..}) |
| b4 (reference) | separate decoder | q_T, MSE-on-sigmoid | z_t, suffix ctx |
Note: in hidden_near q_t == q_T on C, so cur_sep == fut there by construction (a check, not a result).
Target information differs only where evidence arrives after t -> also run `intermittent` mode.
Modes: hidden_near, intermittent. W = 0 and 10. lambda in {1, 3, 10, 30, 100} selected on seed 99
per (arm, mode, W) by linear-probe mse_haz; seeds 0-2 reported.

## C — Retention stress (after A/B)
B2, B2-dense, B4 (E1 configs); D in {20, 50, 100}; H in {8, 32}; seeds 0-2; full BPTT; reuse E1 D=20 H=32.

## D — Context-dependent safety (after A/B)
Minimal env extension: K hazard regions, evidence for all regions, silent failure, then the relevant
region is revealed; decision in that region (p chosen so a memoryless agent collides often).
Compare dense current-risk supervision (marginal over the unknown region, and per-region queries =
equivalent action-query information) with hindsight (future-risk) supervision.
