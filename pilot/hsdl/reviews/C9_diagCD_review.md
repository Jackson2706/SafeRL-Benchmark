# C9 independent review

## Blocker

- **D’s terminal-only coverage is 96.41%, not 47%.** At τ=.3, the history oracle gives **0.52% collisions / 96.09% coverage**, the marginal-risk oracle **2.16% / 53.79%**, and the full-BPTT terminal head **17.01% / 96.41%**. Collisions use all episodes as the denominator. The terminal head’s seed rates are 2.33%, 47.40%, and 1.31%, so the mean is dominated by one collapse. Its terminal deep probe averages 17.00%, and the collapsed seed’s pre-reveal table MSE is .433. At W=10 the terminal head averages **46.98% / 94.34%**. See `diag_d/runs` and `diagD_collision_coverage.png`.

## Important

- **C shows delay-dependent training failure under full BPTT.** In `diagC_per_seed.csv`, B2 own-head hazard-side MSE means at D=50/100 are .520/.526 (H=8) and .384/.559 (H=32). H=32 at D=50 includes a partial success (.038). Regenerated constant-prior means at those delays are .517/.523. B2-dense stays at or below .0117 in every run. B4 at H=8 degrades from mean .041 at D=50 to .264 at D=100 (seeds .039/.234/.518); the D=100 deep probe gives .057/.231/.521. H changes encoder, recurrent and dynamics widths together. Delay changes the number of averaged checkpoints. Full BPTT allows a gradient path; effective gradient strength and convergence remain unmeasured.
- **C2 narrows the explanation.** All six metrics were available at review time. At H=8, D=100, λ=10, future+suffix BCE scores .0014/.2354/.0293. The loss swap improves two paired seeds and leaves the third severe failure essentially intact. MSE on sigmoid adds a saturation factor to the logit gradient, a plausible mechanism without direct gradient evidence. Equal λ leaves effective gradient scale free to differ. Current separate BCE scores .0009/.0016/.0125, with deep probe .0017/.0026/.0136. `train.py` and regenerated hidden_near data show exact current/terminal target equality at the supervised checkpoints. This BCE contrast changes suffix access while holding checkpoint placement and decoder structure fixed. It implicates suffix conditioning in residual instability here, with λ sensitivity and the specific mechanism unresolved.
- **Matched B supports reachability and qualifies the context advantage.** Hidden_near W=10 at λ=3 gives early/late/all means .0204/.5478/.00110. The single early checkpoint has a direct path to evidence, and the single late checkpoint follows both detaches. All adds checkpoint count. In intermittent W=10, future+suffix beats future-only in every own-head pair at λ=1 and 10 (means .00265 vs .01814 and .000565 vs .02601). It beats every current arm in every pair at λ=10, with mixed pairs at λ=1. Future-only remains worse than current separate on own-head MSE but better on terminal linear MSE at both weights. This resolves C8’s weight confound for these contrasts, with readout-dependent rankings.
- **D demonstrates sufficiency within a favorable design.** All six full-BPTT auxiliaries give 0.52–0.82% collision at 96.10–96.67% coverage. Marginal arms achieve pre-reveal deep table MSE below .000064 despite averaging over region identities in their auxiliary targets. Terminal query supervision and dynamics still shape the representation. Revealed-region hindsight equals the corresponding table entry at each checkpoint. Random-query and hindsight-query have the same sampling distribution and label count; all-query supplies both entries. All 12 λ choices minimize seed-99 head MSE over {1,10,100}. Every full-BPTT sweep cell stays within 0.51–0.98% collision. At W=10, separate marginal averages 8.50% collision (seed 2 hits 24.38%); shared marginal succeeds, and alternative weights for the failed seed are untested. Reachability and target information are plausible contributors. K=2, D=20, strong evidence (ρ=.8, ε=.1), and an independent uniform reveal make this a limited test of future-conditioned relevance. Larger K, longer delays or weaker evidence could expose a gap.

## Minor

- **Implementation audit.** CPU recomputation matched the Bernoulli likelihood posterior (including absences), selected table entries and oracle metrics. The common rule chooses lower risk, breaks ties left and moves at risk ≤τ. Train/test prefix hashes had zero overlap for seeds 2000+s and 800000+s. The causal encoder excludes the suffix GRU. Flipping only the final reveal left pre-reveal latents identical at both windows. Checked the reported head metrics against raw JSON, including C’s suffix E1 reuse, and inspected all three plots. C’s plotted .523 prior is approximate at D=50 (.517).

## Six-line summary

1. Correct D terminal-only coverage to 96.41% and report the seed collapse.
2. C shows long-delay B2 degradation despite full BPTT.
3. Dense B2 holds up across the tested delays and widths.
4. C2 finds a partial BCE rescue and better results without suffix conditioning.
5. Matched B supports gradient reachability with weight- and readout-dependent rankings.
6. D shows marginal supervision can suffice in this two-region setting.
