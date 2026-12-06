# ECS-RL implementation plan

Baseline on 5e6420b: 40 tests passed and five external simulator tests skipped.

1. Implement structured context, time-uniform Bernoulli evidence, exact retrieval, a finite HiGHS polytope, and three-way classification. Verify the seven-observed-cell counterexample numerically before integrating the learner.
2. Implement diagnostic outcome constraints and finite predictive VOI. Exercise safe, unsafe, and no-feasible-probe cases.
3. Connect the existing DQN, counted runtime, checkpoint state and task adaptation hooks. Use one-transition Bernoulli risk and a union-bound episode budget.
4. Derive the ICML 2024 extended-Q operators and rewards from the paper. Check a finite shared-dynamics instance and distinguish benchmark adaptation.
5. Implement the compositional environment, common splits and YAMLs, evaluator-side diagnostics, and CPU smoke experiments.

The implementation now includes all six finite-context modules, independent RO/MV/PS code, the shared hazard environment, preflight configurations, and checkpoint adaptation. The CPU suite, wheel build, Ruff and CLI smoke checks are recorded in the experiment guide. Paper-level reproduction, multi-seed inference, and validation of assay assumptions outside the fixture remain open.
