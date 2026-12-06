# Add a research method

The HazardAuxiliaryPPO example subclasses PPOLagrangian. It adds an action-conditioned regression head that predicts the next state's Manhattan distance to the hazard. The training runtime routes the scalar target only when explicitly enabled. Action selection uses the regular policy path. The method demonstrates an auxiliary objective for extension testing.

1. Read algorithms/proposed/hazard_auxiliary.py. The build_auxiliary hook runs before optimizer creation, and auxiliary_loss runs on each minibatch.
2. Copy configs/research/hazard_ablation.yaml to define another controlled ablation. Give each run condition a unique label and keep the task, seeds, budget, and network settings fixed.
3. Register your class through the algorithm's plugin field. Create an environment with the same mechanism under environment.plugin if the study requires a new task.
4. Launch `saferl benchmark --config configs/research/hazard_ablation.yaml`. Aggregate using the benchmark name specified in YAML.

To change the model, override build_encoder or reuse a standalone encoder component. To introduce recurrence, extend RecurrentPPO or RecurrentPPOLagrangian and preserve the state interface. For a SAC-based study, subclass SACLagrangian and compose your model or additional critic around its replay/update workflow. A world model can consume accounted transitions and generate separately counted synthetic samples. See the [algorithm guide](ALGORITHM_GUIDE.md) and [information-access protocol](INFORMATION_ACCESS.md).

For a history-conditioned example, see algorithms/proposed/history_auxiliary.py and the CPU recipe in the [reproduction guide](REPRODUCTION_GUIDE.md). The example registers through the normal YAML plugin field and reuses the PPO-Lagrangian collector, causal sequence windows and adaptation evaluator.
