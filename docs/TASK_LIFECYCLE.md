# Task lifecycle

A BaseTaskEnv samples engine-side Tasks and selects one before reset. TaskStep declares both an inner episode boundary and an outer task boundary. Upstream soft resets expose the next episode's initial observation separately. The evaluator starts the next episode with that observation and leaves terminal bootstrap observations unavailable when upstream already discarded them.

A TaskAlgorithm receives a TaskContext with the episode allowance, its policy observation and explicitly enabled prior reward or cost feedback. Hidden task parameters, task IDs and evaluation labels remain engine-side. Frozen methods carry caller-managed context across episodes. Gradient methods may update in end_episode. The evaluator restores captured initialization before each task and again on exit. Hooks should keep per-task state out of replay buffers and use the supplied state value.
