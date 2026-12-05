# SafeRL-Benchmark development

- Resolve algorithms and environments through the registries and implement the public contracts in core.
- Keep proposed methods separate from stable baselines. Preserve scientific objectives and document any changes that affect reproducibility.
- Route policy observations, training evidence, and evaluation evidence separately. Keep real interaction accounting and terminal versus truncation semantics intact.
- Add contract tests for new environments or algorithms. Label smoke results accurately and keep generated results, checkpoints, and external research checkouts out of Git.
