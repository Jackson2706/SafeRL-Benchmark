# Architecture

The core defines public spaces, policy observations, training evidence and evaluator evidence. Concrete plugins enter through a composition root. Algorithms depend on the core and shared learning components. The engine owns environment instances and exposes a counted transition stream. Evaluation receives a separate environment and invokes only the policy action interface.

A benchmark defines one task, budget, seed schedule and selection protocol. Changes to the information budget or scenario produce distinct comparison records. Runs store raw episode outcomes and fully resolved configurations. Analysis consumes run artifacts independently of the learning stack.

## Dependency boundaries

| Layer | Responsibility |
|---|---|
| core | Abstract contracts, spaces, typed data channels, plugin registry and capability declarations |
| environments | Native and upstream task adapters, observation wrappers, task and state semantics |
| components | Networks, distributions, experience storage, normalization, return estimation and optimization utilities |
| algorithms | Learner-owned policy and optimization state, including replay or rollout behavior |
| engine | Environment lifetime, counted collection, isolated evaluation, checkpoint I/O and metric artifacts |
| analysis | Reads run artifacts and derives seed-level statistics and figures |
| config.py and cli.py | Configuration composition, concrete plugin names and command routing |

The training loop caps each call at the next evaluation boundary. A minibatch or rollout may shorten to honor the boundary. The learner retains control over its updates and any replay, model-generated or offline samples. Synchronous collection lanes can step a prefix so each interaction budget has an exact final boundary.

A transition keeps the pre-reset terminal or truncated observation for bootstrapping. A terminated transition has no continuation value. A truncated transition can bootstrap, while GAE propagation and recurrent state reset at either boundary.

Information routing is explicit and typed. Runtime returns allowlisted training fields, the evaluator consumes evaluation evidence, and the policy receives only observations and its own state. The benchmark records protocol and method hashes so changes to spaces, sources, seeds, objectives or hyperparameters can be identified downstream.

The latest checkpoint is committed after a complete evaluation boundary. It stores the trainer counters and learner state. On resume the engine trims CSV tails written after that boundary. A run lock serializes checkpoint writers. Serializing environment state is optional and determines whether the next trajectory can continue exactly.

Phase II adds task-aware contracts alongside the conventional path. Offline methods receive a distinct optimizer clock, and the adaptation evaluator owns episode boundaries and feedback routing. Published reference data and external checkpoints use a provenance-aware reproduction path; their outputs remain distinct from native experiment logs. See the [task lifecycle](TASK_LIFECYCLE.md).
