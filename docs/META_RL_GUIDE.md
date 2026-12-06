# Safe Meta-RL guide

Set adaptation_mode to gradient and declare gradient_adaptation. Collect support experience from authorized PolicyFeedback. Recompute differentiable likelihoods inside end_episode and return the number of applied updates. Evaluation action selection and experience observation run without gradient tracking. The native evaluator never calls train_until and snapshots initialization for each task.

Meta-training support/query clocks and exact MAML with penalty and SafeMeta implementations for the five reference environments remain open. A valid outer objective must depend on the task-adapted parameters. See the source manifest for the available references and the missing method configurations.
