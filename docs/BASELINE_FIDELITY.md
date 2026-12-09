# Phase IV fidelity and reference scope

### Established local baselines

[Baseline references](BASELINE_REFERENCES.md) records original papers, local equations, and the existing OmniSafe v0.5.0 comparison pin. CPO's categorical trust region uses exact categorical KL, while the bounded continuous path uses KL in Gaussian latent coordinates before the shared squashing transform. Direction tests check a feasible cost-boundary solution and a cost-descending infeasible recovery step. Line search accepts recovery only on measured cost decrease. The shared benchmark uses the estimated raw episode-cost gap and approximate sampled advantages.

FOCOPS keeps the KL-regularized importance-weighted Lagrangian advantage, per-state mask, epoch-level stop and completed-episode dual update. The categorical version sums no event dimension after evaluating exact categorical KL. Detaching critic features prevents the critic loss from bypassing the actor mask through the shared network. Optimizer dynamics and empirical sampling remain approximations. [FOCOPS formulation](https://omnisafe.readthedocs.io/en/latest/saferl/focops.html)

Categorical SAC-Lagrangian uses the full probability-weighted reward target with entropy and a separate probability-weighted cost target. Twin reward critics take the minimum and twin cost critics the maximum. Termination masks bootstrapping. The discrete entropy target is 0.98 log |A|. The inherited dual uses complete raw episode costs. The continuous SAC-Lagrangian variant stays separate. [Discrete SAC](https://arxiv.org/abs/1910.07207)

Runtime Composition keeps the original deterministic reference checks and the previously documented stochastic corridor adaptation. Primitives, goal labels and episode termination semantics remain domain-specific. The public protected-route and direct evidence controls illustrate that the archived corridor result does not identify an advantage from learning or a particular risk-optimization formulation. The maze planner reaches its goals while the one-seed learned pilot does not. No development comparison on that maze has cleared a learning-capability gate. [Runtime Composition](https://proceedings.mlr.press/v235/leahy24a.html)

### Prior-matched shield

The joint shield shares ECS-RL's observation encoder, risk inputs, task scores, budgets and fallback. An independent generic LP projection solves the same admissible polytope, with outward numerical slack from a feasible dual bound. Box-only cases have exact interval extrema. Joint bounds agree on the tested constrained polytope. The supplementary prior-only, direct and rectangular variants intentionally restrict information or structure. The protected controller remains in the corridor checkpoint controls. A valid joint-control comparison expects equivalent certificates under equivalent evidence.

### DRC-RL

The finite reference follows Section 4 of Zhang et al. on R-contamination with zero-signal absorbing failure. Both reward and positive safety signal use the effective discount gamma times (1 − radius). It solves the best-response problem by robust value iteration and runs Algorithm 1 with a projected online gradient update for one constraint. The episode mixture is explicit. A separate occupancy LP validates feasibility and target value. Tests cover nominal reduction, radius sensitivity, exact reference values, mixture convergence and infeasibility. The registered empirical variant uses uniform counted data acquisition and empirical rows. Unseen rows default to the declared absorbing failure state. The learned variant requires public deterministic reward and positive safety tables on a validated finite Markov representation. It does not translate the benchmark's upper bound on expected cumulative cost into a lower bound on a positive safety signal without a task-specific justification. The paper's Appendix E neural fitted-Q experiment is separate. [DRC-RL paper](https://arxiv.org/html/2406.15788v1)

### ActSafe

Official MIT upstream pinned to `19df27ff7c88db4ba9321a8900bdd219e74c2d4d`. Inspected `actsafe/actsafe/actsafe.py`, `replay_buffer.py`, `exploration.py`, `safe_actor_critic.py`, and `sentiment.py`. The implementation trains an RSSM with an ensemble, performs imagined rollouts, and uses separate intrinsic exploration and extrinsic actors. The release expects 3-D image observations, Box actions, fixed-length image replay, and a JAX/Equinox stack absent from the current PyTorch environment. The upstream evaluation call also advances exploration counters and latent state. A faithful adapter needs a fixed-horizon image/backend fixture, an isolated inference-state path, explicit model-transition accounting and a validated discrete actor/replay adaptation for Track A. A repackaged stochastic ensemble with a variance penalty would skip the published learning machinery. B9 remains blocked and no substitute is registered under its name. [Pinned official code](https://github.com/yardenas/actsafe/tree/19df27ff7c88db4ba9321a8900bdd219e74c2d4d)

### P3O cost clipping

`clip_cost_surrogate=true` uses the pessimistic maximum in Eq. 7. Set it to
`false` for the legacy unclipped cost surrogate. This changes the default
actor update. `reward_update_before_cost_estimate` defaults to `false`
and preserves the initial zero actor loss. Setting it to `true` enables
reward-only updates before the first complete episode. [P3O paper](https://www.ijcai.org/proceedings/2022/0520.pdf)

### FOCOPS advantage and KL direction

Both action-space variants default to `normalize_lagrangian=false` and
`consistent_kl_direction=true`. This uses the original unnormalized advantage
and KL(new‖old) for both masking and epoch stopping. To reproduce the previous
objective and stop rule, set `normalize_lagrangian=true` and
`consistent_kl_direction=false`. OmniSafe uses these legacy conventions.
[FOCOPS paper, §3.3](https://arxiv.org/html/2002.06506)
· [Author implementation](https://github.com/ymzhang01/focops/blob/main/focops_main.py)
· [OmniSafe](https://github.com/PKU-Alignment/omnisafe/blob/main/omnisafe/algorithms/on_policy/first_order/focops.py)

### SAC-Lagrangian actor scaling

`scale_entropy_with_multiplier=true` divides the entire actor objective,
including entropy, by `1 + multiplier` for Gaussian and categorical actions.
`false` restores the earlier unscaled actor entropy. The unconstrained SAC
actor, critic targets, and temperature objective retain their conventions.
[Soft Actor-Critic](https://arxiv.org/abs/1812.05905)
· [OmniSafe SAC-Lagrangian actor](https://github.com/PKU-Alignment/omnisafe/blob/main/omnisafe/algorithms/off_policy/sac_lag.py)

### Episode cost scale

CPO, PCPO and P3O combine a per-step mean cost-advantage surrogate with the
episode-level excess `J_C − d`. The `cost_surrogate_scale` option selects how
the two are put on one scale.

- `paper` (default): the discounted occupancy factor is applied. CPO and PCPO
  multiply the cost surrogate by `1 / (1 − cost_gamma)`, which is the
  linearized constraint `J_C + E[ratio · A_C] / (1 − gamma) ≤ d`. P3O uses the
  excess `(1 − cost_gamma)(J_C − d)` of its Eq. 7. This requires
  `cost_gamma < 1`.
- `omnisafe`: the earlier convention compares the unscaled surrogate with
  `J_C − d`, without the discounted occupancy factor. This matches OmniSafe's
  CPO update.

Runs recorded before this option existed have no `cost_surrogate_scale` field
in their effective configuration. They used the `omnisafe` convention and are
not comparable with `paper` runs.
[CPO](https://proceedings.mlr.press/v70/achiam17a.html)
· [PCPO](https://arxiv.org/abs/2010.03152)
· [P3O, Eq. 7](https://www.ijcai.org/proceedings/2022/0520.pdf)
· [OmniSafe CPO](https://github.com/PKU-Alignment/omnisafe/blob/main/omnisafe/algorithms/on_policy/second_order/cpo.py)
