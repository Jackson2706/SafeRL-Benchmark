# Safe ICRL guide

TaskAlgorithm supports cross-episode history without changing act or the conventional evaluator. Declare history, feedback and frozen adaptation capabilities before running a method. Encode the previous action and observed reward/cost alongside the current observation. Keep future-return training labels out of policy feedback.

The HistoryAuxiliary example uses a causal Transformer and masked teacher windows, with policy imitation and a next-cost target. It is an independent development example. See the reproduction guide for the published baselines and author-supplied assets.
