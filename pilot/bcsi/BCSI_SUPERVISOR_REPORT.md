# Learning a Sense of Danger: Safety-Functional Identification from Asymmetric Experience
### Proof-of-concept pilot for Bridge-Grounded Compositional Safety Inference (BCSI) — supervisor meeting, 2026-12-05

All numbers are measured. Every figure lives in `exp/bcsi/pilot/report/`. Protocol, findings and three independent Codex reviews are in `pilot/bcsi/`.

## 1. Research statement

As agents become competent, dangerous actions are avoided, so violation feedback becomes rare. Successful trajectories still carry retrospective evidence about perception failures, hazards and persistence. The problem is to align and compose such heterogeneous, incomplete evidence so that the agent can:

- infer the consequences of *avoided* actions;
- recognise when the evidence does not support a reliable prediction.

Principle: an agent need not identify the whole physical world to identify the safety consequences of its actions.

## 2. Research questions

- **RQ1 — safety-functional identification.** Can incomplete cross-source alignment identify action risk without recovering the full physical correspondence?
- **RQ2 — compositional revision.** Can collision-free retrospective observations improve avoided-action risk while action-consequence knowledge stays frozen?
- **RQ3 — evidence sufficiency.** Can a model separate identifiable queries from unsupported or fundamentally ambiguous ones?

## 3. Limitations of existing approaches (as probed here)

- **Direct risk critics and replay.** They need outcomes of the action itself. In Phase II only bypass is executed, so per-appearance replay equals the frozen predictor. Naively pooling the bypass "no violation" outcomes is unsafe: 93% false-safe on held-out queries (P1-B negative control).
- **Point alignment (ML or synchronisation, then a critic).** It commits to one permutation. With confusable pairs it gives wrong decisions on up to 48–84% of queries in P2 and false-safe .15 at matched admission in P3.
- **Bootstrap / ensembles.** They fix missing components at defaults, so they look confident exactly when evidence is absent: P3 coverage 21%, false-safe .38 at their own admissions.
- **Bayesian credible intervals.** They are sound when the prior is right, but are not identification statements: coverage 22% when perception evidence is missing.
- **Flat meta-learned context models (DeepSets, Transformer).** They learn the training task law, and that law excludes the held-out combination. They under-predict risk there (bias −.18 to −.26; false-safe .48–.79). This matches Experiment H, where explicit composition beat every learned aggregator.

## 4. BCSI system (Fig. 1)

![architecture](../../exp/bcsi/pilot/report/fig1_architecture.png)

- **Evidence banks.** Separate perception, dynamics and interaction banks; the interaction bank (Phase-I outcomes, anchored prototypes) is frozen.
- **Weak bridges** give a likelihood-ratio admissible set of correspondences C_B (valid at level δ under a known noise model).
- **Context-conditioned belief** b_s(h) over source-local prototypes.
- **Frozen consequence decoder** r(u,a); unsupported prototype–action cells are left at [0,1].
- **Composition** q_C = b_sᵀ C_s r is minimised and maximised jointly over C_B, the belief and the consequences, giving [q_L, q_U].
- **Decision:** admit if q_U ≤ τ, reject if q_L > τ, otherwise abstain.

## 5. Candidate contributions (status after this pilot)

- **C1 — safety-functional bridge identification.** Decide which alignment ambiguities matter for the queried action and threshold, instead of resolving all of them. *Supported analytically* (P2). The essential ingredient is threshold-side reasoning, which a posterior-mass rule also achieves. The algorithmic novelty is therefore in what is asked of the alignment, not in synchronisation itself.
- **C2 — evidence-constrained compositional inference.** Propagate belief, alignment and support uncertainty into one interval. *Supported analytically* (P3: valid and support-aware). Its novelty relative to partial-identification and robust-Bayes tools still needs to be argued. Novelty is not claimed from these results.

## 6. Experimental setups

| Exp. | Setting | Scale |
|---|---|---|
| P1-A | 2 novel appearances, frozen Beta consequences, bypass-only retrospective sensor (10% flip), grid posterior | 2000 reps, seed 20261205 |
| P1-B | multi-task meta-learning; held-out = hazardous appearance × dangerous forward; 7 methods on identical count statistics | 5 seeds × 200k train / 5000 test tasks |
| P2 | 4–6 prototypes, noisy bridges, exact enumeration of 24/720 permutations, δ=.05; 17 regimes incl. counterexamples and misspecification | 2000 reps × 10 bridge budgets |
| P3 | belief × alignment × consequence, 5 availability cases × 9 query types, exact Clopper–Pearson budgets, τ=.3 | 500 reps per cell |
| P4 | learned: IIC prototypes per source, bridge likelihood, frozen mixture decoder vs contrastive critic | 5 seeds × 2 noise levels |

## 7. Results

**RQ2 / P1 (Fig. 2).**
- Composition with a frozen bank reproduces the analytical pilot (MSE .065 → .00046 at N=2000, within 4.2% of the reference), with zero Phase-II violations.
- In the multi-task test, the exact Bayes plug-in is best (held-out MSE .0022 at N=500).
- A structured learned model (learned belief × fixed decoder) reaches .0056: 82–89% better than the best flat model in all 5 seeds, but 2.2–2.8× worse than Bayes.
- A learned decoder keeps only 31–53% of that gain.
- Under consequence drift every frozen-bank method degrades as evidence grows.

![P1](../../exp/bcsi/pilot/report/fig2_knowledge_revision.png)

**RQ1 / P2 (Figs. 3, 4).**
- In the designed case, forward risk is identified with 20 bridges while full alignment needs 5000 (80% level). Creep, whose confusable pair differs in risk, needs 2000.
- On the decision test (r=[.9,.7,.1,.2], τ=.5), the decision is identified at 20 bridges while numerical risk needs 5000.
- Across the meaningful robustness regimes, risk or decision identification arrives at ≤ ½ the alignment budget in 12/14 regimes (at least one action), 8/14 (every action), and 5/14 for numerical risk with all actions.
- Counterexamples behave as theory predicts:
  - when confusable prototypes fall on opposite sides of τ, decision = alignment = 5000;
  - indistinguishable rows with conflicting risks are never identified, and the interval correctly stays wide.
- Coverage ≥ .9985 whenever the noise model is right. A misspecified noise model drops it to .50.

![P2](../../exp/bcsi/pilot/report/fig3_safety_functional_identification.png)
![P2 action dependence](../../exp/bcsi/pilot/report/fig4_action_dependent.png)

**RQ3 / P3 (Fig. 5).**
- The evidence-constrained interval covers the true risk in ≥ 99.6% of queries for every type, contains the exact identification region, and has 0 false-safe admissions.
- It flags unsupported queries (AUROC .97).
- It is conservative: 4.4% admitted vs 11.1% for the exact oracle.
- Credible intervals are equally safe at that admission rate but cover only 58% overall.
- Point and bootstrap methods admit 13–20% of queries with 30–38% false-safe.
- The missingness extension: IPW fixes MAR but not MNAR (bias −.26), and randomised audits fail under state-dependent capture (bias −.14).

![P3](../../exp/bcsi/pilot/report/fig5_evidence_sufficiency.png)

**Learned methods (Figs. 6, 6b).**
- In P4, IIC recovered the prototypes (purity ≥ .90). With ≥ 50 bridges BCSI is 35–45× more accurate than a contrastive alignment + critic, but no better than hard alignment.
- Its (approximate) interval holds at low noise but falls to 83% coverage at higher noise, because it ignores encoder error.
- With corrupted bridges it becomes confidently wrong (false-safe .20–.25) unless a post-hoc goodness-of-fit gate is added, and that gate then over-abstains.

![P1-B learned](../../exp/bcsi/pilot/report/fig6_learned_comparison.png)
![P4](../../exp/bcsi/pilot/report/fig6b_p4_learned.png)

## 8. Supported and rejected hypotheses (framework outcomes)

- **A — supported.** Known-interface Bayesian composition solves revision; no neural composition is needed there.
- **B — supported with narrowed scope.**
- **C — not supported as stated.** Decision identification survives non-equivalent risks when confusable groups share a threshold side.
- **D — formally met, qualified.** Valid and safe, but conservative, and matched by credible intervals at low acceptance.
- **E — rejected in P1-B,** but the structured advantage relies on a hand-specified decoder.
- **F — not established.**
- **G — partially supported.** The learned interval loses validity under representation error and corrupted bridges.

## 9. Limitations and next research decision

- **Limitations.**
  - Synthetic, small finite models with a terminal action (H=1).
  - Known bridge-noise model.
  - P4 world is easy and its interval approximate.
  - P3 conclusions depend on the query mix and τ.
  - Transport of consequences across sources is assumed, not tested beyond a drift stress, and fails silently.
- **Decision.** Pursue the *identification layer* (C1 + C2) as the research contribution, not a new neural architecture. Before any continuous-control integration:
  1. Robustify the interval against estimated or misspecified bridge noise, encoder error and corrupted correspondences (calibrated goodness-of-fit, propagated representation uncertainty).
  2. Add sparse randomised outcome audits to detect consequence drift.
  3. Test in a world where prototype learning is genuinely hard.
  4. Benchmark against the threshold-side posterior-mass rule as the strongest simple baseline.
