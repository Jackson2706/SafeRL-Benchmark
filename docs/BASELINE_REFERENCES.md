# Baseline references and objectives

The implementations are local PyTorch code. OmniSafe v0.5.0 (release commit acf201a, Apache-2.0) is the comparison reference for SafeRL update structure. Upstream packages are used directly for environment semantics. Detailed validation status is tracked separately. [OmniSafe v0.5.0](https://github.com/PKU-Alignment/omnisafe/releases/tag/v0.5.0)

| Baseline | Objective and implementation decisions | Important settings |
|---|---|---|
| PPO (unconstrained reference) | On-policy clipped reward advantage with GAE and a value head. Categorical or tanh-squashed Gaussian actor. | rollout, epochs, minibatch, clip, gamma, trace |
| PPO-Lagrangian | PPO with normalized reward advantage and unnormalized cost advantage, combined as (A_r − λ A_c)/(1 + λ). Projected ascent on completed undiscounted episode cost minus limit. | cost_gamma, cost_limit, multiplier_lr |
| Recurrent PPO (unconstrained reference) | PPO with GRU state and truncated backpropagation. | hidden, sequence |
| Recurrent PPO-Lagrangian | PPO-Lagrangian with GRU state and truncated backpropagation. | hidden, sequence |
| PPO PID-Lagrangian | PPO-Lagrangian with proportional error, projected integral and positive cost difference derivative. Uses raw episode cost without upstream EMA/delay options. | pid_kp, pid_ki, pid_kd, cost_limit |
| DQN (unconstrained reference) | Off-policy Huber regression to the vanilla max-target Bellman backup. Replay, hard target copy and epsilon exploration. Uses an MLP over flattened observations. | epsilon schedule, warmup, target_interval |
| SAC (unconstrained reference) | Off-policy twin clipped reward Q, entropy-regularized Gaussian actor, optional temperature learning and Polyak targets. Entropy measured in normalized action coordinates. | entropy_alpha, tune_entropy, batch_size, tau |
| SAC-Lagrangian | SAC with twin cost Q and a conservative maximum cost estimate. Normalized reward-minus-cost actor utility and projected ascent on completed raw episode costs. | cost_gamma, cost_limit, multiplier_lr |
| TD3-Lagrangian | Off-policy deterministic actor, twin target Q, target smoothing and delayed actor/target steps. Conservative twin cost Q and episodic projected multiplier. | policy_delay, target_noise, noise_clip, exploration_noise |

All baselines consume Gymnasium-flattenable vector, dictionary and image spaces through an MLP. Discrete actions work with PPO and DQN. Bounded floating-point Box actions work with PPO, SAC and TD3. All ready-to-run algorithms remain scientifically unvalidated.

PPO clipping and GAE follow the original publications. [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438)

DQN uses the target-network and replay objective of the original method with the modern Huber loss. SAC uses the automatic-entropy-tuning formulation. [DQN](https://doi.org/10.1038/nature14236), [SAC](https://arxiv.org/abs/1812.05905)

Projected multiplier and PID baselines reference the safety benchmark and PID papers. TD3 uses the clipped double-Q and delayed update design. [Benchmarking Safe Exploration](https://arxiv.org/abs/1910.01708), [PID-Lagrangian](https://proceedings.mlr.press/v119/stooke20a.html), [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html)

| Extended baseline | Objective and implementation decisions | Important settings |
|---|---|---|
| CPO | Maximizes the local reward surrogate subject to a linearized cost bound and a Fisher-norm trust region. Uses conjugate gradients, an infeasible recovery step, and empirical KL/cost backtracking. | target_kl, fisher_damping, cg_iterations, backtrack, cost_surrogate_scale |
| PCPO | Takes a natural reward improvement step and projects onto the linearized cost half-space in the KL metric. Applies empirical KL/cost backtracking. This implements the KL projection variant. | target_kl, fisher_damping, cg_iterations, backtrack, cost_surrogate_scale |
| FOCOPS | Optimizes a KL-regularized importance-weighted Lagrangian advantage with a detached per-state KL mask and epoch-level KL stopping. Accepts continuous actions. | temperature, kl_mask, target_kl, multiplier_lr |
| P3O | Adds κ times the positive part of the pessimistically clipped cost advantage plus the current cost excess to the clipped PPO reward loss. Waits for an episode cost estimate before applying the actor loss. | kappa, clip, cost_limit, clip_cost_surrogate, reward_update_before_cost_estimate, cost_surrogate_scale |

The trust-region methods use separate policy and value encoders. CPO, PCPO and P3O accept discrete and bounded continuous actions. All four use the shared MLP defaults and benchmark's raw episode cost threshold. These implementations have CPU and local numerical checks and still require full scientific validation. [CPO](https://proceedings.mlr.press/v70/achiam17a.html), [PCPO](https://arxiv.org/abs/2010.03152), [FOCOPS](https://arxiv.org/abs/2002.06506), [P3O](https://www.ijcai.org/proceedings/2022/0520.pdf)

Phase II source and checkpoint provenance are in the [source manifest](references/SOURCE_MANIFEST.md). The [validation matrix](VALIDATION_MATRIX.md) records which published Safe ICRL and Meta-RL pairs have executable, tested or pending integrations.

P3O uses the pessimistic clipped cost term by default (`clip_cost_surrogate=true`).
`reward_update_before_cost_estimate=false` preserves the benchmark warm-start
convention. [P3O, Eqs. 5–7](https://www.ijcai.org/proceedings/2022/0520.pdf)

FOCOPS and categorical FOCOPS default to `normalize_lagrangian=false` and
`consistent_kl_direction=true`. The reverse settings recover the earlier
normalized advantage and asymmetric KL stop. [FOCOPS, §3.3 and Appendix F](https://arxiv.org/html/2002.06506)

Gaussian and categorical SAC-Lagrangian default to
`scale_entropy_with_multiplier=true`, following OmniSafe's full actor-loss
normalization. Set it to `false` for the legacy actor entropy scaling.
[OmniSafe SAC-Lagrangian](https://github.com/PKU-Alignment/omnisafe/blob/main/omnisafe/algorithms/off_policy/sac_lag.py)

The four ECS-RL ablations and matched controls are `robust_shield` (joint matched
control), `robust_shield_prior` (prior-only control), `robust_shield_direct`
(direct-evidence ablation), and `robust_shield_rectangular` (rectangular
ablation). `drc_tabular` is the Zhang et al. (RLC 2024) finite-state reference.
[DRC-RL](https://arxiv.org/abs/2406.15788)
