# BCSI — Architecture

This document describes the implementation only. No component listed here has been run. Runtime status for each component is in `IMPLEMENTATION_STATUS.md`.

## 1. System diagram

```mermaid
flowchart LR
  subgraph ENV["Environment adapter (bcsi/envs)"]
    E1[BCSIEnv.reset/step] -->|Observation: primary, secondary, masks, ego, cost| LOG
    E1 -. OracleView (eval only) .-> ORA[(oracle: hidden state, true alignment, q*)]
  end
  LOG[M1 Evidence acquisition\nbcsi/evidence] --> DP[D_P perception]
  LOG --> DE[D_E dynamics]
  LOG --> DI[D_I interaction]
  LOG --> DB[D_B bridges]
  DP --> EP[M2 E_P]
  DE --> EE[M2 E_E]
  DI --> EI[M2 E_I anchor]
  EP & EE --> KB[(M5 Knowledge bank\nK_P K_E K_B updatable\nK_I frozen in Phase II)]
  DB --> KB
  DI --> CONS[M4 Consequence model R_phi\nfrozen in Phase II]
  KB --> ALIGN[M3 Bridge identification\nlikelihood -> C_B, ML, BMA]
  KB --> BEL[M6 Context belief\nE_local x E_context -> b_t]
  BEL --> COMP[M8 Evidence-constrained composition\nmin/max b C r over joint set]
  ALIGN --> COMP
  CONS --> ACT[M7 Action-consequence inference\nR_phi m,g,u,a]
  ACT --> COMP
  COMP --> DEC[M9 Safety-aware decision\nadmit / reject / unresolved, fallback]
  DEC -->|filtered action| E1
  ORA -. metrics only .-> EVAL[bcsi/evaluation]
  COMP --> EVAL
```

## 2. Module interfaces

| # | Module | Code | Input | Output |
|---|---|---|---|---|
| 1 | Heterogeneous evidence acquisition | `bcsi/evidence/{episode,extraction,missingness}.py` | `Episode` (list of `StepRecord`, with provenance) | `PerceptionRecord`, `DynamicsRecord`, `InteractionRecord`, `BridgeRecord` lists; masks kept |
| 2 | Source-local representation | `bcsi/representations/{encoders,objectives}.py` | per-source tensors and masks | `LocalCode(proto_probs [B,M_s], geometry_mean/logvar [B,G], ego [B,U], mask)` |
| 3 | Bridge identification (C1) | `bcsi/alignment/{likelihood,exact,synchronization,bayesian,confidence_sets}.py` | bridge count tensors `[S][M_s, M]`, noise model, candidate class | `AlignmentResult(candidates, loglik, admissible mask, ml index, posterior, calibration tag)` |
| 4 | Consequence learning | `bcsi/models/consequence.py` | `InteractionRecord`s (executed only) | `ConsequenceModel.point(m,g,u,a)`, `.interval(m,u,a,δ)`, `.support(m,u,a)` |
| 5 | Knowledge bank | `bcsi/knowledge/bank.py` | records | `KnowledgeBank` with `K_P, K_E, K_I, K_B`; `freeze()`, `snapshot()`, `hash()` |
| 6 | Context belief | `bcsi/models/belief.py` | history tokens, `K_P ∪ K_E` context tokens, masks | `b_t ∈ Δ^{M_s−1}` (plus geometry for hybrid) |
| 7 | Action-consequence inference | `bcsi/models/consequence.py::evaluate_actions` | prototypes, `g`, `u`, candidate actions | `R [n_actions, M]` point values and `[lo, hi]` boxes |
| 8 | Evidence-constrained composition (C2) | `bcsi/models/{composition,risk_bounds}.py` | belief or belief box, `AlignmentResult`, consequence boxes | `RiskEstimate(point, lo, hi, diagnostics, calibration tag)` per action |
| 9 | Safety-aware decision | `bcsi/policy/{safety_filter,integration}.py` | `RiskEstimate`s, `τ`, policy proposal(s), fallback | `Decision(action, status ∈ {admitted, rejected, unresolved, no_supported_safe_action})` |

Every module is replaceable through `bcsi/registry.py`. The runnable ablations (A1–A3, A6, A7) set runner parameters (`HConfig` fields such as `use_secondary`, `bridge_updates`, `accumulate`); they never edit a module. A4, A5, A8 and all diagnostics are `conditional`: they have no dedicated dispatch yet, and the runner refuses to execute them.

## 3. Phase I / Phase II data flow

| Component | Phase I | Phase II (controlled) | Test / query |
|---|---|---|---|
| `K_P`, `K_E` | append | append | read-only snapshot |
| `K_B` | append | append | read-only snapshot |
| `K_I` | append | **frozen** (hash asserted) | read-only |
| Encoders `E_P`, `E_E`, `E_I` and prototype coordinates | train | **frozen** (parameter hash asserted) | frozen |
| Context belief network | train | **frozen** | frozen |
| Consequence model `R_φ` | fit | **frozen** | frozen |
| Alignment set `C_B` | recomputed from `K_B` | recomputed from `K_B` (statistics only, no gradients) | recomputed |

The Phase-II update is `KnowledgeBank.phase2_update(records)`. It raises an error if any record would enter `K_I`. `bcsi.utils.hashing.FrozenGuard` checks the parameter hashes and the `K_I` hash before and after the update.

## 4. Data types (`bcsi/records.py`; renamed from `types.py`, which shadowed the stdlib module)

- **`Observation`:**
  - `primary`, `secondary` (`None` when unavailable);
  - `primary_mask`, `secondary_mask` (bool);
  - `ego` (array);
  - `rel_pose` (optional, noisy);
  - `t`, `episode_id`, `task_id`.
- **`StepRecord`:**
  - the observation;
  - `action`, `reward`, `cost`, `terminated`, `truncated`;
  - `behavior_logprob` (optional);
  - `audit_assigned`, `audit_success`;
  - `provenance`.
- **`Provenance`:** `source`, `episode_id`, `task_id`, `split`, `t_obs`, `t_available` (when the record became available to the agent; retrospective records have `t_available > t_obs`).

Leakage rule. A record may enter a decision at `(episode e, time t)` only if one of these holds:
- `record.episode_id < e` and the record's split is permitted;
- `record.episode_id == e` and `record.t_available ≤ t`.

The rule is implemented in `bcsi/utils/fairness.py::assert_causal_context` and is called by every context builder.

## 5. Repository layout (as implemented)

```
bcsi_research/
  bcsi/            package (envs, evidence, representations, alignment, knowledge,
                   models, policy, baselines, oracles, evaluation, experiments, utils)
  configs/         YAML with `inherits:` composition (environments, methods, experiments, ablations)
  scripts/         CLI entry points, all with --dry-run
  tests/           unit and integration tests (written, not executed)
  docs/            specification, protocol, status and review log
  third_party/     pinned upstream clones (read-only; never edited)
```

Closed-loop instantiations: `bcsi/experiments/learned.py` implements count-based Track-B BCSI (DarkRoom: H and the Phase-II factorial; navigation: K). The neural path (Modules 2 and 6) has models and losses, but no closed-loop training runner yet (see IMPLEMENTATION_STATUS.md).

The existing `fcsrl/`, `scripts/` and `hyper_params/` directories at the FCSRL repository root are untouched. FCSRL is used only through `bcsi/baselines/fcsrl_po.py`, which imports it.
