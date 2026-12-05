# Diagnostic findings (A, A2, B, C, D) — 2026-12-04

No new method is proposed. All numbers are test-split means over seeds 0–2 (risk MSE on
recoverable-hazard sides at the decision step unless stated; lower is better). Raw data:
`exp/hsdl/diag_*`, tables/plots `exp/hsdl/diag_report/`, W&B tags `hsdl-diag` + `DiagA|DiagA2|DiagB|DiagB-fixed-lambda|DiagC|DiagD`.
Codex reviews: `reviews/C6` (plan), `C7` (A), `C8` (B + A2), `C9` (C, D, matched-λ B, C2). Ponytail is not installed
on this machine; its principles (minimal code, reuse) were followed manually.

## A — Representation accessibility (18 frozen E1 checkpoints; `diag_a.py`, `diag_a2.py`)
Readouts matched in data/steps (15k Adam steps, lr 3e-3); convergence checked.

| readout | B2 full | B2-dense full | B4 full | B2 W=10 | B2-dense W=10 | B4 W=10 |
| --- | --- | --- | --- | --- | --- | --- |
| original head | 0.00041 | 0.00047 | 0.00085 | 0.551 | 0.0084 | 0.0019 |
| re-initialised head (same arch) | 0.0052 | 0.00028 | 0.00030 | 0.538 | 0.00079 | 0.00053 |
| linear, pooled over t (E1 metric) | 0.030 | 0.00067 | 0.0022 | 0.537 | 0.0026 | 0.0021 |
| MLP 16 / 64 / 256, pooled | 0.0064 / 0.0058 / 0.0054 | ~0.0003 | ~0.0005 | ~0.539 | ~0.0009 | ~0.0006 |
| MLP 256x2, pooled | 0.00081 | 0.00003 | 0.00002 | 0.550 | 0.00004 | 0.00004 |
| linear, decision step only | 0.00062 | 0.00059 | 0.00085 | 0.551 | 0.0018 | 0.0016 |
| MLP 256x2, decision step only | 0.00002 | 0.00002 | 0.00002 | 0.576 | 0.00002 | 0.00005 |
| + LSTM cell state (MLP, step T) | 0.00001 | 0.00001 | 0.00002 | 0.569 | 0.00002 | 0.00011 |
| A2: fresh never-seen episodes (MLP, step T) | 0.00001 | 0.00001 | 0.00001 | 0.581 | 0.00000 | 0.00002 |
| constant prior predictor | 0.523 | | | 0.523 | | |

A2 cross-time transfer (linear probe fit at step 3, tested at step 22; fit locally ≈ 0.0006–0.0018):
B2 full 0.575, B4 full 0.115, B2-dense full 0.032.

A2 fresh-data probes (Codex C7 blocker): B2 at W=10 scores 0.527 (linear) / 0.581 (MLP) vs the constant
prior 0.523, worse than the prior in every seed, so the information is absent, not merely memorised away.
Caveats: per-time-step linear probes (3k steps each) failed the 1% convergence check (1.6–14%); they are
used only qualitatively. Transfer fits converged (<0.3% change).

## B — Supervision mechanism isolation (`train.py` SUP arms; λ tuned on seed 99, plus matched-λ check)
All arms: terminal BCE + λ·BCE auxiliary on the same checkpoints C = {2..21}; own-head risk MSE.

**hidden_near, truncated W=10, matched λ=3** (`diag_b/fixed`): all checkpoints 0.0011; single EARLY
checkpoint (t=2, inside the evidence's BPTT window) 0.020; single LATE checkpoint (t=21, beyond both
detaches) **0.548 = B2's failure**. Tuned arms (λ 10–30): dense current-risk shared 0.0010, separate
0.0023, future-risk + context 0.0011, B4 0.0019, B2-dense 0.0084, B2 0.551.
Here q_t ≡ q_T on C, so current vs future target cannot differ (verified exactly).
**hidden_near, full BPTT**: every arm's own head 0.0003–0.0012 (no difference that matters).

**intermittent, W=10, matched λ** (target information now differs: later evidence arrives):
| arm | λ=1 | λ=10 |
| --- | --- | --- |
| current risk, shared head | 0.0029 | 0.0074 |
| current risk, separate head | 0.0028 | 0.0067 |
| current risk + future context | 0.0036 | 0.0095 |
| future risk, no context | **0.018** | **0.026** |
| future risk + future context | 0.0027 | **0.00056** (best in all 3 seeds) |
Context-only control (decoder sees no memory): auxiliary BCE 0.117 vs 0.017 with memory; its encoder is
bit-identical to B2 (zero gradient), so the context is not a memory bypass. Full BPTT intermittent: all arms
≈0.0002–0.0005 except future-without-context 0.0086. Plot: `diag_report/diagB_fixed_lambda.png`.

## C — Retention stress (B2, B2-dense, B4; D ∈ {20,50,100}; H ∈ {8,32}; full BPTT)
Own-head risk MSE (prior ≈ 0.52). Plot: `diag_report/diagC_risk_vs_D.png`.
| H, D | B2 terminal | B2-dense | B4 hindsight |
| --- | --- | --- | --- |
| 32, 20 | 0.0004 | 0.0005 | 0.0009 |
| 32, 50 | **0.38** (seeds 0.04 / 0.55 / 0.56) | 0.0002 | 0.0020 |
| 32, 100 | **0.56** | 0.0003 | 0.0007 |
| 8, 20 | 0.0019 | 0.0029 | 0.0009 |
| 8, 50 | **0.52** | 0.0050 | 0.041 (0.0008 / 0.116 / 0.0067) |
| 8, 100 | **0.53** | 0.0060 | **0.26** (0.039 / 0.234 / 0.518) |
C2 (H=8, D=100, λ=10, both BCE): current-risk separate head (no context) 0.0009 / 0.0016 / 0.0125;
future-risk + future context 0.0014 / **0.235** / 0.029. Targets are identical here, so the remaining
difference is the suffix-context input. The failing seed's auxiliary and base losses both stay high
(0.194), i.e. an optimisation stall, not a context shortcut (the decoder did not fit the target).
MSE-on-sigmoid (B4) vs BCE explains part of B4's failure (2 of 3 seeds improve), not all.
Caveat: H changes encoder, recurrent and dynamics widths together; gradient strength not measured.

## D — Context-dependent safety (2 regions, region revealed after the silent failure)
`env.make_regions`: each region has one hazardous side; evidence for both regions in 3 steps; D=20 silent
steps; the relevant region is revealed at the last step. Decision rule: move to the lower-risk side unless
its risk > τ=0.3. Collision rate over all episodes / coverage (fraction moved). Plot: `diagD_collision_coverage.png`.
| | full BPTT | W=10 |
| --- | --- | --- |
| history oracle | 0.52% / 96.1% | same |
| marginal-risk oracle (region-blind before reveal) | 2.16% / 53.8% | same |
| terminal only | **17.0%** / 96.4% (seeds 2.3, 47.4, 1.3%) | **47.0%** / 94.3% |
| dense marginal risk, shared head | 0.54% / 96.2% | 0.70% |
| dense marginal risk, separate head | 0.52% / 96.1% | **8.5%** (seed 2: 24.4%) |
| dense per-region risk, all regions | 0.54% | 0.59% |
| dense per-region risk, one random region | 0.54% | 0.64% |
| hindsight risk, revealed region | 0.82% | 0.65% |
| hindsight risk + future context (B4-like) | 0.65% | 0.86% |
Pre-reveal probes (MLP on z_{L-2} → both regions' risks): all auxiliary arms ≤ 0.0003 MSE at full BPTT,
including the marginal arms whose targets never name the region; terminal-only 0.147 (one seed 0.433).
Hindsight-on-revealed-region has the same label count and values as random-region dense queries and
performs the same. Limitation of the test: K=2, D=20, strong evidence (ρ=0.8, ε=0.1), uniform reveal.

## Answers

**1. Is safety information genuinely lost, or merely difficult to extract?** Both, depending on the regime.
- Short delay (D=20) + full BPTT: *not lost*. B2's decision-step probes (incl. on fresh episodes) recover the
  exact risk as well as B2-dense/B4 (MLP 1e-5). E1's B2 deficit and B4 advantage were artefacts of a readout
  pooled over time: B2's risk code drifts during the silent period (probe fit at t=3 tested at t=22: 0.575 vs
  B2-dense 0.032, B4 0.115).
- Truncated BPTT, or full BPTT with D ≥ 50: *genuinely lost* for terminal-only supervision. Every readout,
  incl. LSTM cell state and fresh-data probes, is at the prior level (≈0.52).

**2. Why does ordinary hindsight supervision work?** Because it puts safety supervision on earlier recurrent
states whose gradients can reach the evidence, not because the target is about the future. At matched λ a
single early checkpoint rescues retention and a single late one does not (0.020 vs 0.548); dense *current*
risk supervision (identical targets in hidden_near) works as well or better than future-risk supervision;
future context is unnecessary there, and future-risk targets *without* context are the worst arm when later
evidence exists (label noise). Dense/hindsight supervision also keeps the risk code stable over time.
Context helps only in one cell (intermittent, W=10, λ=10).

**3. When do B2-dense and B4 fail?** B2-dense did not fail in any tested setting (full BPTT with D ≤ 100 and H ∈ {8, 32}; W=10 only at D=20).
Its D-analogue fails partially only when the dense target lacks the needed distinction AND credit is cut
(marginal risk, separate head, W=10: 8.5%, one seed 24%). B4 fails with small capacity and long delay
(H=8, D=100: 0.26, one seed total), and this failure follows the future-context input (BCE future+context
still fails a seed; BCE current-risk without context does not) as an optimisation stall, cause unresolved.

**4. Does future-conditioned safety relevance expose a meaningful unresolved limitation?** *Not in our test.*
With the relevant region revealed only after the failure, every dense or hindsight arm reached oracle-level
collisions at full BPTT, including dense *marginal* supervision, and hindsight on the revealed region was
equivalent to per-region dense queries. The only failures again combine cut credit assignment with a target
that lacks the distinction. Our design was easy (K=2, D=20, strong evidence); a gap at larger K / longer D /
weaker evidence is untested, so this is a negative result for this design, not a general one.

**5. Is there sufficient evidence to retain our research problem?** *Only in a narrower, re-stated form.*
Supported: terminal-only safety supervision of recurrent representations loses recoverable hazard evidence
under silent failures once delays are long (D ≥ 50, even with full BPTT) or credit is truncated, and this
causes real decision failures (D: 17–47% collisions vs 0.5% oracle). Not supported: a need for hindsight
*distinctions*, future-conditioned targets, or context; dense causal supervision with **exact** current risk
solves every case we tested. The unresolved question the evidence points to is therefore not "which
auxiliary loss", but **where dense, history-conditioned risk targets come from when no exact posterior
exists**: B1 (dense supervision with realised Monte-Carlo outcomes instead of exact risk, E1) was 50–100x
worse than exact-target dense supervision (own head 0.044 vs 0.0005), though B1 also differs in loss and
discounting, so this is a lead to test, not a result. The B4/context optimisation stall at low capacity is a
second, smaller open issue. Recommendation: keep the problem only as "retaining recoverable safety evidence
when dense risk labels are unavailable or noisy"; the next diagnostic should replace exact q_t by sampled
outcomes / learned teachers before any method is designed.

## Negative results (explicit)
- Pairing (HSDL) adds nothing (E1, confirmed). - Future targets and future context are not needed for
retention (B, C2, D). - Balanced sampling does not help (E1). - E1's "B2 forgets at full BPTT" was a probe
artefact (A). - Future-conditioned relevance showed no unresolved limitation in our 2-region test (D).

## Reproduce
`bash pilot/hsdl/run_diag_a.sh; bash pilot/hsdl/run_diag_a2.sh; bash pilot/hsdl/run_diag_b.sh;
bash pilot/hsdl/run_diag_b_fixed.sh; bash pilot/hsdl/run_diag_c.sh; bash pilot/hsdl/run_diag_c2.sh;
bash pilot/hsdl/run_diag_d.sh; python -m pilot.hsdl.analyze_diag a; python -m pilot.hsdl.analyze_diag bcd`
(the bcd plots read the per-seed CSVs written by the analysis snippets recorded in this session; see
`diag_report/*.csv`).
