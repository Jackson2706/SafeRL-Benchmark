# Learning history datasets

The teacher collector reuses the existing algorithm registry and counted Runtime. Each record includes flattened policy observation, executed action, raw reward and cost, next observation, terminal flags, and teacher step/update/episode order. Independent history artifacts use a versioned manifest and the SHA-256 of transitions.jsonl. A partial file from a failed teacher run is visibly named transitions.partial and has no valid manifest.

Use separate task identities and supply held-out task IDs to generation and training. The debug recipe fixes the training hazard layout. Offline evaluation rejects task IDs that were not declared held out. For externally defined tasks, the caller is responsible for assigning truthful physical task identities.

Windows stream in learning order and carry context across episode boundaries within one teacher/task. The utility for episode-local RTG/CTG excludes unfinished suffixes. The current example trains condition-free action imitation and an auxiliary step-cost predictor. Offline budgets count optimizer updates and sampled tokens, with zero simulator steps. Teacher generation interactions are reported separately. Mid-run resumption and the paper-specific Safe AD data converter remain pending.
