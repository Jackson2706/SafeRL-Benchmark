# SafeRL-Benchmark development

- Resolve algorithms and environments through the registries and implement the public contracts in core.
- Keep proposed methods separate from stable baselines. Preserve scientific objectives and document any changes that affect reproducibility.
- Route policy observations, training evidence, and evaluation evidence separately. Keep real interaction accounting and terminal versus truncation semantics intact.
- Add contract tests for new environments or algorithms. Label smoke results accurately and keep generated results, checkpoints, and external research checkouts out of Git.
- For task-aware methods, preserve fixed task identity across inner episodes and retain only authorized feedback. Keep task switches separate from episode resets and honor simulator soft resets.
- Keep published aggregates, external checkpoint evaluations, and independent training runs distinct. Record upstream revisions, asset hashes, and any protocol differences.
- A source-level bridge, a short smoke test, and a scientific reproduction are different validation milestones. Apply each claim to the exact method and environment tested.
