# Algorithm guide

Implement setup, act, train_until and checkpoint methods from BaseAlgorithm. Declare supported spaces, cost dimensions, learning paradigms and evidence requirements in Capabilities. Policy state is passed explicitly by the caller and reset at episode boundaries. The evaluator calls inference_context around evaluation.

Use PPO's build_encoder hook to return an nn.Module with output width equal to the last configured hidden layer. PPO builds actor and value heads around that representation. Extend PPOLagrangian to reuse cost GAE, the cost value head and dual updates. Extend SACLagrangian to reuse the bounded Gaussian actor, replay collection and twin reward and cost critics. Override build_critics for a custom critic while maintaining the two-Q interface. Any change to the learning objective should receive its own method identifier and reference.

For recurrence, the GRU PPO variants save the rollout's incoming hidden state and train on contiguous chunks of length up to sequence. Reset hidden state when an episode ends. An observation at a time limit still participates in bootstrap estimation. Hidden states cached across optimization boundaries are detached.

For model-based or hybrid methods, add the relevant paradigms and compose a WorldModel implementing predict. Step the real environment only through the runtime and record generated transitions separately. Offline and model transition counters are available. The current benchmark clock uses real transitions, so a pure offline method requires its own budget clock before it can run through this trainer.

A shield should implement ActionIntervention on policy observation and proposed action. A shield permitted to see more information changes the deployment protocol. Replay should store the action actually executed.

A vectorized plugin can declare vectorized support and set training.lanes above one. Runtime.collect_batch steps a prefix of lanes and rejects any batch that would exceed the next evaluation boundary. Track policy state per lane and use a shorter batch at the boundary. Built-in learners currently use one lane.

For ICRL and Meta-RL, implement TaskAlgorithm and declare the adaptation capabilities. The scope of gradient adaptation is covered in the [Meta-RL guide](META_RL_GUIDE.md). Offline plugins can implement OfflineTaskAlgorithm and use the optimizer-update scheduler in engine/offline_runtime.py.
