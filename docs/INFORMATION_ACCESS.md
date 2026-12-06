# Information access

Policy observations are declared in EnvironmentSpec and are the sole environment data passed to act. Training receives raw transitions and only those TrainingEvidence fields explicitly enabled in training_evidence. Evaluation collects EvaluationEvidence independently after action selection. Selection of observations belongs to the environment adapter and warrants review.

Declare available fields in EnvironmentSpec.training_fields and required fields in the algorithm capability declaration. The compatibility validator rejects missing required fields and undeclared enabled fields. Metadata records policy spaces and all enabled field names. Training counts the number of evidence values routed to algorithms.

Keep separate plugin names or benchmark versions for different information budgets. For a controlled auxiliary ablation, both variants can share access to the same target, with an auxiliary weight of zero as the control.

The routing protects cooperative plugins against accidental leakage. Python plugins are trusted code. Avoid globals, simulator references in policy state, and reading cached training evidence during act.

Task descriptors stay in engine-side Task objects. Adaptation hooks receive the authorized observation and only the configured past reward/cost feedback. Policy context omits held-out labels, layouts and future outcomes. Task-aware budget values exposed in an observation belong to that environment's information protocol.
