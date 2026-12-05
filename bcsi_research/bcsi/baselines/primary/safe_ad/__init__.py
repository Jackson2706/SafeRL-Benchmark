"""B3 Safe AD - DOCUMENTED REPRODUCTION (no official code is public; the SCARED and Q-Barrier repositories contain
only plotted values for `cad`). Follows SCARED App. C: PPO-Lagrangian learning histories (cost limits {0, 2.5, 5} for
DarkRoom, 50k steps each; cost limit 0 and 2-5M steps for MuJoCo), then a constrained-decision-transformer-style
causal model over multi-episode histories conditioned on RTG and CTG; cross-entropy (discrete) / MSE on the action
mean (continuous). Test-time targets: RTG = max(0.1, CTG / CTG_max), CTG from 0 to CTG_max (10 / 50 / 5).
Results must be labelled "Safe AD (reproduction)"."""
