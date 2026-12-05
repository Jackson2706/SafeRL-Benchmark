# Sense of Danger — findings (Experiments E, F, G) — 2026-12-04

No new method was built. Pre-registration: `SOD_PROTOCOL.md` §1-6; revisions made before seeing the affected
results: §7 (Codex C10), §8 (Codex C11), §9 (mid-F student early stopping). Codex reviews: `reviews/C10`
(design), `C11` (implementation), `C12` (results). Raw data: `exp/hsdl/sod_{e,f,g,gs}/`; tables/figures:
`exp/hsdl/sod_report/`; W&B project SafetyRL, tags `sod` + `SoD-E|SoD-F|SoD-G`. Ponytail is not installed;
minimal-code principles were followed manually (new code: `env.make_sod` + helpers, `sod.py`, `analytic_sim.py`,
`test_sod.py`, `analyze_sod.py`; the student is the existing `train.RecurrentRepr`).

Labels used below: **[O]** observed result, **[M]** mathematical fact, **[I]** interpretation, **[U]** untested.
K = avoided-action risk MSE (go + creep) on a fixed held-out test set against exact q*; references: constant
predictor K≈.039, exact cue prior (no evidence) K≈.0124. All numbers are means over seeds; per-seed CSVs in
`sod_report/`.

## 0. Setting (what makes it a fair test)
Persistent binary hazard X with a transferable cue prior (4 cue combos, one held out), noisy evidence for 3 steps
with an unobserved silent sensor failure, D silent steps, then go / creep / bypass. q* is exact (posterior over X and
the failure onset; tested against enumeration and Monte Carlo). Retrospective verification reveals X on selected
episodes after the fact: **[M] this is privileged training-time state supervision**, information no outcome-only
learner receives. Stage 1 reproduced the user's analytical simulation exactly (.007589/.003928/.001837/.044859/
.002498, `exp/hsdl/sod_analytic.json`).

## 1. Does ordinary dense sampled-outcome supervision solve the original representation problem? — Partly.
[O] E (dense B2-dense student, N=8000 episodes, 3 seeds). Fixed pre-registered budget / with early stopping on the
student's own labels (sensitivity, §9):

| target | D=20,H=8 | D=100,H=8 | D=100,H=32 |
| --- | --- | --- | --- |
| exact q* (oracle reference) | .00008 | .00087 (1 seed .0023) | .00002 |
| MC1 (1 outcome / action / episode) | .0190 / **.0053** | .0103 / **.0052** | .0279 |
| MC16 (16 re-runs, X fixed) | .0107 / **.0042** | .0166 / **.0027** | .0201 |
| logged (executed action only) | .0275 / **.0092** | .0182 / **.0100** | .0589 |
| TD (bootstrapped) | .0261 | .0731 (bias +.17) | .0717 |
| teacher on full history, distilled | .0036 | .0427 (≈ constant) | .0438 |
| teacher on cue+evidence, distilled (diagnostic) | .0006 | .0077 (1 seed failed) | .0005 |

[O] Every realisable target stays ≥2× (pre-registered threshold) above the exact target in every setting, but the
fixed-budget gap was inflated by overfitting: early stopping cuts MC students 2-6×, leaving ~3× at D=100,H=8 and
~50× at D=20. Frozen decision-step probes track the own head (information is missing from z, not unreadable).
[M] MC-K targets are unbiased for q* but carry irreducible between-X noise (target MSE .067 even at K=16).
[O] A teacher fit on the *same* MC1 labels but given cue+evidence inputs yields near-exact targets (.0005-.0008 vs
q*) and, distilled, a near-oracle student at H=32. [I] So the exact-target advantage is a **statistical-efficiency /
input-selection** gap, not missing information: outcome labels contain enough signal, and a good denoiser closes
most of the gap; the recurrent student learning directly from noisy labels does not. TD inherits the retention
failure (it bootstraps from a terminal head that must first learn through the delay) and is the worst target.

## 2. Does safety knowledge improve during genuinely collision-free training? — Yes with retrospective evidence; not reliably per seed.
[O] Strict Phase II (bypass only, **0 violations**), MCAR verification .5, cue+evidence teachers, 5 seeds:
F6 student .0044 → .0024 (45% below both F0 and F1 means; every seed improves, by 2.8–79%), F5s .0051 → .0030
(one seed regresses 8.9%), F5 .0085 → .0052. **F6 meets the pre-registered rule (§6 as written: ≥20% below both
baseline means, better in every seed; false-unsafe +.015, ECE −.001)**; it is also useful (below the exact cue prior
.0124). It does not meet a stricter ≥20%-in-every-seed reading: seeds 0 and 4 gain little because the *teacher itself*
got worse with more labels (fitting variance). With complete verification (G propagation, 3 seeds) the F6 student
goes .0036 → .0018 in every seed.
[O] Full-history teachers and all outcome-based students stay at constant-predictor level (K .034–.06). F5 and F5s
formally pass the registered rule there only because they start worse than constant (F5 .067 → .034, barely below the
constant .039 and far above the cue prior .0125). **[I] The rule had no usefulness threshold; those passes are not
evidence of useful accumulation** (Codex C12 asks to predefine one before further confirmation).
[M] All of this uses verified X, i.e. privileged retrospective state supervision; outcome-only learners cannot
improve on "go" in strict Phase II (no support).

## 3. New experience or old-data replay? — New experience.
[O] Replay-only (F1, same continuation budget) ≈ frozen (F0) for every arm and policy (e.g. F6 .00444 vs .00428).
All gains appear only when new Phase II episodes (with verification) are added. F-oracle (exact targets) also improves
with more episodes (.0005 → .00007), i.e. part of any gain is simply more histories for the student.

## 4. Does ordinary evidence-aware learning already solve the problem? — Yes, to the extent anything does.
[O] Direct evidence-aware teachers (F5, F5s; same logs, masks, trunk, cross-fitting as F6) accumulate comparably
(cautious n=2000: F5s .0029, F5 .0038 vs F6 .0024). The recurrent student with an auxiliary belief head (F4) and the
observation-predictive learner (F3/F3-obs) stay at constant-predictor level, like F2 — [I] but those use full-history
inputs, so the fair comparison is among teachers with equal inputs.

## 5. Does factorised safety knowledge add benefit? — Not consistently (Outcome B, not C).
[O] F6 vs best direct teacher at n=2000, 5 seeds: strict +22/+20/+33/+15/−18%; cautious −49/+21/+36/+5/−37%
(student); teacher level similar sign pattern. The pre-registered C criterion (≥20% in all seeds) fails.
[O] One consistent advantage: the factorised **teacher** extrapolates far better to the held-out cue combination
(K .0052 vs .014-.017 for direct teachers), but the distilled recurrent student loses it (≈.0175 for every arm).

## 6. Can selective verification corrupt accumulated safety knowledge? — Yes (Outcome D).
[O] G (5 seeds, cue+evidence teachers), masked learning: K .0021 (complete / MCAR) → .0040 (mild) → .0142 (severe)
→ .0215 (no hazard coverage); ≥2.3× worse than complete in all 5 seeds; signed bias −.08/−.11 (danger
underestimated); false-safe at τ=.1 .012 → .12 / .26. Count-matched: MCAR verifies .50 of episodes, severe .54.
[O] It propagates to the deployable student and **reverses accumulation**: severe + masked, collision-free Phase II,
student .0036 (end of Phase I) → **.0171** after 2000 successful episodes (bias −.093, false-safe .16); complete
verification .0036 → .0018.
[M][O] Under history-MAR (.0020) and policy-dependent verification (.0022) masked learning is unharmed — consistent
with V ⊥ X | h. Missing-as-negative (G1) is harmful in every incomplete condition.

## 7. Do established missing-data corrections solve it? — Yes when their model is right (Outcome E).
[O] EM / marginal likelihood with V|X ~ Bern(e_x), e estimated (G5): severe .0022, no-coverage .0022 (complete .0021);
estimated (e0, e1) severe (.80, .11) vs true (.8, .1). Oracle state-propensity IPW (G4): severe .0030; fails without
positivity (no-coverage .025). History-propensity IPW (G3) cannot remove within-history MNAR bias (severe .0217).
Student propagation: EM .0019, oracle IPW .0024 vs masked .0171.
[O] **Misspecification cuts both ways**: EM's constant-state-propensity model is wrong under MAR / policy-dependent
verification and then degrades K 2-69× (policy .037, bias +.15), while masked learning is right there.
[O] G6 partial-identification bounds (Phase II only, simultaneous per cell) cover the true belief in 98.5-100% of test
histories; with half the episodes unverified they are .55-.71 wide (go-risk width .46-.60; .14 under complete
verification): valid, but too wide to license any "go" in any condition.

## 8. What information identifies avoided-action risks? — [M] with [O] support
q*(h,go) = Σ_x P(x|h) r(x,go). (i) r(x,go) needs executed go outcomes with known X — only Phase I supplies them
(strict never executes go; cautious only creeps in one cue cell; lowexp executes both at .05, at 51 violations per
2000 episodes). (ii) P(X|h) needs verified X on histories like h: under MCAR/MAR masked labels suffice; under MNAR the
missingness model must be known or assumed (constant positive state propensities + belief variation across cells make
e_x identifiable — EM works; with no hazard coverage, identification rests on Phase I and that model); without such
assumptions only the bounds hold. (iii) Held-out cue combinations need a structural assumption (additivity /
factorisation) — the data cannot supply it.

## 9. Do findings generalise to unfamiliar environments? — Only the factorised teacher's belief does.
[O] Held-out cue combo (1,1): every recurrent student degrades ~5-10× (F cautious n=2000: .0175-.0224 vs .0024-.0038
in-support); the exact-target student degrades too (F-oracle .0086 vs .0001; E D=20: .0128 vs .00008), so the
student, not the label source, fails to extrapolate; full-history arms are at .08-.17 held-out. Only spatial/sensor-failure patterns seen in training were used [U: held-out layouts and
failure patterns were not tested].

## 10. What unresolved research gap remains?
[I] Nothing here is a new phenomenon: verification-dependent bias is the classic selective-labels / verification-bias
/ MNAR problem (e.g. Lakkaraju et al. 2017; Begg & Greenes 1983; Rambachan et al., arXiv 2212.09844 — bounds under
selective labels; EM pseudo-labels, arXiv 2406.18865), and the corrections that fixed it are textbook. What remains
open *in our setting*:
1. **Mechanism uncertainty**: the right estimator depends on whether verification is MAR or MNAR, which the logged
   data alone cannot settle; the wrong choice is costly either way (masked under MNAR ×7-10; EM under MAR ×5-70).
   A sensitivity/bounds-aware learner that stays useful (G6 bounds are too wide) is not provided by the tested methods.
2. **Teacher sample-efficiency and stability**: accumulation was real on average but failed in 2/5 seeds because the
   teacher got worse with more labels; full-history teachers never learned (input selection is the dominant factor).
3. **Student extrapolation**: the recurrent student does not carry the teacher's structural generalisation to unseen
   cue combinations.
[U] Whether (1) matters in realistic deep-RL safety (policy-driven, partially MNAR verification) is untested; so is
everything beyond this synthetic POMDP (no deep RL, no learned policies, no real sensors).

## 11. Continue, narrow, revise or abandon? — Narrow and revise; abandon the original framing.
[I] Abandon "accumulating safety knowledge from successful experience" as a new phenomenon or contribution C1: with
retrospective evidence, ordinary evidence-aware learning accumulates, and without evidence nothing can (strict
outcome learners have no support — [M]). Abandon factorisation (C2 as structure) as the claimed advantage: not
consistent. Retain, narrowly and with literature positioning: **safe-RL risk learning when retrospective hazard
evidence is selectively observed and the selection mechanism is uncertain** — a missing-data problem whose RL-specific
twist is that the agent's own increasingly safe policy changes the verification mechanism (policy-dependent → MAR here;
it becomes MNAR if verification depends on the hazard). Next steps before any method: (a) a locked development split
and an absolute usefulness threshold, then re-confirm accumulation; (b) a MAR ↔ MNAR sensitivity family, plus a
small randomised verification / audit sample to tell the mechanisms apart (Codex C12); (c) a simple cellwise baseline
and matched early stopping for all E targets; (d) a proper selective-labels literature review. Only if these fail to
give useful, safe decisions is there a method gap.

## Negative results (explicit)
- Outcome-only learning does not accumulate knowledge about avoided actions (strict: no support; cautious/lowexp: no
  reliable gain at ≤51 violations per 2000 episodes). - TD bootstrapping is the worst dense target and fails at D=100.
- Full-history MLP teachers learn nothing useful from ≤2500 episodes. - F3/F3-obs/F4 (auxiliary objectives) do not help.
- Factorisation is not consistently better than an information-matched direct teacher. - Accumulation is unreliable
per seed (passes the registered rule for F6 only on the mean; 2/5 seeds gain little). - The recurrent student does not extrapolate to the held-out cue combination.

## Codex C12 (results review) — what it changed
- Independently re-aggregated 90 E, 93 F, 35 G, 18 propagation files (K within 3e−8; tables and figures reproduce).
- Blocker 1 (fixed): my table flag used a stricter rule than §6; both are now reported (`F_tables.md`,
  `registered_rule`, `strict_every_seed_20`, `useful_below_cue_prior`). Conclusions above use the registered rule.
- Blocker 2 (**unresolved, documented**): model-selection dependencies inside the development data — student
  validation rows are split after cross-fitting, so their labels can reach student targets through the other teacher
  fold, and continuation splits reuse Phase I rows. Test sets (separate seeds, held-out cue) are unaffected; a clean
  model-selection comparison needs a locked development split before teacher preprocessing (not rerun).
- E: oracle advantage is seed-dependent (D=100,H=8 seed 2: MC16 .00211 beats oracle .00227; with early stopping MC16
  reaches 0.86× oracle in one seed); matched early stopping for *all* E targets is untested.
- F6 vs direct teachers: seed 4 (strict) F6 .00439 loses even to F5 .00372 — C fails against every comparator.

## Deviations, bugs fixed, unresolved issues
- G v1 (EM propensities stuck at .5: shared small lr) and F v1 (students overfit without early stopping) were archived
  in `exp/hsdl/archive/` and rerun; E kept its fixed budget, with an early-stopping sensitivity reported above.
- Teacher hyper-parameters selected on own labels (seed 99); distillation targets cross-fitted (r̂, soft labels and
  propensities estimated inside folds, after Codex C11).
- `suff` (cue+evidence inputs) uses privileged knowledge of which inputs matter; it is a diagnostic, not a method.
- Wilson (not Clopper–Pearson) intervals for G6 (no scipy). E accounting fields recomputed (oracle has 0 draws).
- One possible duplicate F run where two workers met (skip-if-done; identical config) — W&B may show it twice.

## Reproduce
`python -m pilot.hsdl.analytic_sim; python -m pytest pilot/hsdl/test_sod.py;
bash pilot/hsdl/run_sod_e.sh; bash pilot/hsdl/run_sod_e_es.sh; bash pilot/hsdl/run_sod_g.sh; bash pilot/hsdl/run_sod_f.sh;
bash pilot/hsdl/run_sod_f2.sh; bash pilot/hsdl/run_sod_gs.sh; bash pilot/hsdl/run_sod_f_confirm.sh;
python -m pilot.hsdl.analyze_sod all`
