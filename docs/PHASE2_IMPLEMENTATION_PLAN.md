# Phase II implementation plan

Baseline at 08f307f was clean and all 21 CPU tests passed.

1. Establish task boundaries, explicit feedback routing and a task adaptation evaluator.
2. Verify paper and released implementations against pinned references. Keep upstream source and artifacts outside this repository.
3. Bind the released environments and checkpoints using isolated environments where simulator packages conflict.
4. Add a provenance-aware Figure 1 pipeline for the official aggregate data and independent task logs.
5. Implement training or evaluation bridges only where source and protocol are sufficient. Track missing methods, schedules and assets in the validation matrix.
6. Run CPU contract tests, packaging and lint checks. Keep scientific equivalence and reproduction separate from software checks.

Execution reached the published-data figure, counted debug teaching, offline training, task adaptation and simulator-only checks for all five wrapper aliases. The status document records the missing training integrations and checkpoint equivalence work.
