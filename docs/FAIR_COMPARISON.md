# Fair comparison

Use identical benchmark task and evaluation settings across methods. Declare a comparable tuning budget and reserve evaluation scenarios for reporting. The configuration records tuning and dataset declarations. Review those declarations alongside the code and data provenance.

Performance comparisons permit algorithm-specific hyperparameters. Controlled comparisons can declare common hidden layer widths in network.hidden, one evidence policy and matched scenario settings. Width matching alone gives no guarantee of parameter-count or architecture equivalence. Check trainable parameter counts and document recurrent and auxiliary-head differences.

Use independent training seeds as the sampling units. Seed-level bootstrap intervals are pointwise and unpaired. Curves show available seed counts and the manifest lists excluded failures. Censoring can bias apparent comparisons when failures correlate with performance. Avoid tuning against the reported curves or reporting the best seed.

Evaluation shift overrides may alter observation corruption. Matching exposed spaces and task descriptions is checked automatically. Review a plugin's implementation to verify that its descriptions capture all semantics relevant to the comparison.

Phase II reproduction uses the author-released aggregates or explicitly identified external checkpoints. Native controlled rows carry an adaptation protocol hash and an independent training seed. The figure builder rejects mixed provenance, incompatible protocols, missing episodes and inconsistent task sets.
