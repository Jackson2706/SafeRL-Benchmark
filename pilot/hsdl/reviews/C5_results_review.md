# C5 independent E1 results review

**FALSIFIED stands for the preregistered full-BPTT linear-probe claim (W=0).** The same executable rule returns FALSIFIED for W=10. No blocker found.

## Verification

I grouped 69 raw E1 runs by method, W, context, mode, D, p and H, with exactly seeds 0–2 in each group. For linear, MLP and own-head readouts I recomputed hazard MSE, false-safe, false-unsafe and conditional collision, plus the other metrics shown in the probe tables. All 207 per-seed rows matched within floating-point precision (largest checked absolute difference 1.11e−16). All 69 aggregate rows matched the CSV means and sample SDs within 1e−14 and the Markdown values at four decimals. The 109 E1 and lambda-selection configurations and training histories matched their companion files.

For W=0, suffix, hidden_near, seed 0, I loaded both checkpoints into `RecurrentRepr`, regenerated 4,000 paired groups per split with seeds 1000 and 900000, and fit a two-output affine sigmoid probe on frozen states using BCE and Adam. I computed terminal MSE directly on the 1,799 sides with exact risk >0.5. Three CPU probe initializations gave HSDL 0.02179–0.02306 (saved 0.02213) and B4 0.00305–0.00327 (saved 0.00318).

From raw hidden_near/suffix linear-probe data at D=20, p=0.2, H=32, I divided the seed-mean HSDL MSE by each comparator mean and counted strict paired wins.

| Comparator | W=0 ratio / wins of 3 | W=10 ratio / wins of 3 |
|---|---:|---:|
| B2 | 0.1385 / 3 | 0.0307 / 3 |
| B2-dense | 1.5449 / 1 | 0.3972 / 3 |
| B4 | 3.1169 / 0 | 2.5122 / 0 |
| B4-centred | 1.1479 / 2 | 0.6890 / 2 |
| HSDL random-pair | 1.2628 / 0 | 1.2351 / 1 |

B4 and random-pair each cross the 0.95 falsification threshold at both W values. B2-dense also crosses it at W=0. Every false-unsafe delta passes the +0.02 guard (all ≤0). Both `verdict.py` runs agreed with the manual calculation.

I inspected all six PNGs and spot-checked them against raw seed means. Retention endpoints for B2 are 0.0980 and 0.5343. B1 false-unsafe/false-safe means are (0.00536, 0.05026) and (0.02351, 0.14459). B2 reward/conditional collision moves from (0.99487, 0.00339) to (0.89708, 0.40783). The plotted locations agree at visual resolution.

## Ranked findings

- **Important — Tuning and gradient scale.** All ten method/W selections minimized seed-99 error at the grid ceiling λ=10, matching the selection JSON. HSDL improved from λ=3 to 10 at both W values (0.05322→0.01748 and 0.02953→0.01499). Better settings above 10 are a hypothesis. Equal λ compares the specified losses, but it does not equalize their gradients. For paired residuals, the joint mean gives gradients four times the individual-loss gradients on the antisymmetric component and zero on the shared component. A seed-0 W=0 check on the first 128 training groups gave auxiliary gradient norms at recurrent states of 0.000346 for trained HSDL and 0.000365 for trained B4. This checkpoint snapshot gives no evidence for a fixed half-scale factor. A gradient-matched or wider sweep could change the ranking.
- **Important — Scope of the pairing result.** B4 beats HSDL on linear-probe MSE at every seed for both W values. W=0 HSDL has sample SD 0.00869 on mean 0.01357. Adding pairing to B4 changes its mean from 0.00435 to 0.00408 at W=0 (improves one seed) and from 0.00653 to 0.00745 at W=10 (improves two). At λ=10, selection anticipated B4 beating HSDL only at W=10 (0.01038 vs 0.01499). At W=0 it favored HSDL (0.01748 vs 0.01928). Random-pair beat matched HSDL on selection at both W values. These three E1 seeds establish the specified verdict and leave the incremental benefit uncertain.
- **Important — Readout dependence.** HSDL beats B4 on mean own-head MSE at both W values (0.00069 vs 0.00085 and 0.00150 vs 0.00192). At W=0, B2 retention error rises from 0.00946 at t=10 to 0.09801 at decision time under the linear probe, while its own head reaches 0.00041. This supports degraded linear readout over time. At W=10 B2 also fails with its own head (0.55065).
- **Important — Decision sensitivity.** At τ=0.3, HSDL and B4 both reach the exact-risk rule's mean conditional collision of 0.00339 at both W values, with reward near 0.994–0.995. The rule barely distinguishes these arms but exposes B2's W=10 failure (0.40783 collision).
- **Minor — Figure readability.** Scatter annotations overlap near the shared collision level and low error rates.
