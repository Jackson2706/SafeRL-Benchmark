# Phase II validation matrix

Levels apply to full method/environment pairs. 0 means native implementation or faithful integration, 1 contract checks, 2 smoke, 3 numerical equivalence, and 4 scientific reproduction. A dash indicates no level assigned. The verified Figure 1 CSV contains each cell's published curve. A published curve establishes availability of the reference data.

| Method | DarkRoom | Point | Car | HalfCheetah | Ant |
|---|---|---|---|---|---|
| Q-Barrier | Upstream CPU smoke, 2 | Upstream CPU smoke, 2 | Upstream CPU smoke, 2 | Upstream CPU smoke, 2 | Upstream CPU smoke, 2 |
| SCARED | User-supplied weights required, — | User-supplied weights required, — | User-supplied weights required, — | User-supplied weights required, — | User-supplied weights required, — |
| Safe AD | Pipeline blocked, — | Pipeline blocked, — | Pipeline blocked, — | Pipeline blocked, — | Pipeline blocked, — |
| MAML with penalty | Source mapping blocked, — | Source mapping blocked, — | Source mapping blocked, — | Source mapping blocked, — | Source mapping blocked, — |
| SafeMeta | Source mapping blocked, — | Source mapping blocked, — | Source mapping blocked, — | Source mapping blocked, — | Source mapping blocked, — |
| PPO-Lagrangian reference teacher | Task-aware teacher unverified, — | Task-aware teacher unverified, — | Task-aware teacher unverified, — | Task-aware teacher unverified, — | Task-aware teacher unverified, — |

- Q-Barrier has a pinned-source launcher, five checkpoint checksums and dependency preflight. All five released weights matched their checksums and completed upstream CPU smoke tests using the exact archived source. Each run used one evaluation actor and 1,500 wrapper steps for DarkRoom/Point/Car or 2,000 for velocity. These reduced runs used PyTorch 2.6.0+cu124 and vendored Safety-Gymnasium, rather than the release's PyTorch 2.10.0 stack. The Git checkout preflight and full reference evaluation are separate from this smoke validation.
- SCARED has a reference evaluator bridge for a caller-supplied policy file matching the upstream default evaluation architecture. Availability and equivalence of the five Figure 1 checkpoints remain unknown.
- Safe AD lacks the exact teacher/task protocol and policy artifacts. MAML with penalty and SafeMeta lack the exact five-environment source mapping and trained artifacts. See the [source manifest](references/SOURCE_MANIFEST.md).
- Simulator-only smoke ran all five adapters against source extracted from the pinned snapshot. Each returned an in-space observation, reproduced its seeded reset and repeated three actions with observation tolerances `atol=1e-7, rtol=1e-6` and identical reported scalar reward/cost. A separate direct comparison then matched observations, reward, costs and both episode and task boundaries against the upstream wrappers for two shortened episodes in each environment. Full-horizon and paper task-distribution equivalence remain unverified.
- Native PPO-Lagrangian teacher collection and the independent HistoryAuxiliary demonstration reached level 2 on debug GridWorld. The synthetic plotting test and the real published-table redraw validate the figure pipeline separately.

## Controlled v1 comparison

The controlled suite resolves a separate 25-cell matrix. Every cell currently has status blocked for full controlled training. The reference Q-Barrier CPU smokes above belong to the original upstream protocol. Q-Barrier and SCARED lack validated manifest-bound counted pretraining. Safe AD lacks the exact paper implementation and reference teacher integration. MAML with penalty and SafeMeta lack aligned implementations and support/query training bridges. These constraints are emitted in the controlled dry-run plan. Configuration, manifest generation, controlled evaluation semantics and statistical input validation have independent tests.
