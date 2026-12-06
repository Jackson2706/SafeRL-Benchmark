# ECS-RL Phase II development experiment

Use Python 3.10 or 3.11 with the optional research, analysis, development and W&B dependencies.

```bash
python -m pip install -e '.[research,analysis,dev,wandb]'
saferl benchmark --config configs/benchmarks/compositional_safety/phase2.yaml --dry-run
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m saferl.engine.ecs_experiment \
  --config configs/benchmarks/compositional_safety/phase2.yaml \
  --output artifacts/ecs-development --workers 6 --final
MPLBACKEND=Agg python -m saferl.analysis.ecs_development artifacts/ecs-development
MPLBACKEND=Agg python -m saferl.analysis.ecs_identifiability artifacts/ecs-development/identifiability
MPLBACKEND=Agg OMP_NUM_THREADS=1 python -m saferl.analysis.ecs_adaptation \
  artifacts/ecs-development configs/benchmarks/compositional_safety/adaptation.yaml
python -m saferl.engine.wandb_reporting artifacts/ecs-development --mode offline --report
```

Reinvoke the staged runner with the same arguments to resume recorded checkpoints. The trainer saves at 10k, 25k and 50k with one declared budget and no schedule reset. The final evaluator selects the largest common milestone. It evaluates frozen models on the same immutable manifest, once per final evaluation invocation. The historical deterministic reference and held-out stochastic experiments remain separate.

Six methods use seed IDs 0, 1 and 2, one lane, and shared 64-wide layers. The existing method settings were carried forward without tuning. Training observes masks 0–6. Validation uses seeds 11010–11023 and the nominal training distribution. Final seeds 21000–21099 are explicitly reserved during training. The seen test condition cycles through masks 0–6, yielding 14 or 15 episodes per mask. The three ABC conditions reuse those exact evaluation seeds independently of validation. Cost is a binary physical failure and abort is a separate terminal event. Timeout episodes may end without any of the three recorded success, failure or abort signals.

The benchmark publishes the protected-route contract and engineering envelope for the lower-order gate risk in the method guide. ECS-RL explicitly uses this prior. The five comparison methods receive the same observations and can use the documented environment contract, while their current objectives do not consume that prior as a constraint. The experiment compares complete methods under this disclosed inductive-bias difference. It does not isolate the effect of the prior from the inference architecture. The environment risk parameters were held fixed. The deterministic route oracle and analytic fixture supply truth only in separate analysis processes.

The training return curve shows cumulative mean completed episode return. Main summaries report the mean, sample standard deviation and preliminary t intervals across independent training seeds. For a fixed policy, the episode-level Wilson interval treats seeded episodes as independent conditional samples. In the seen mixture it is a descriptive binomial approximation to a fixed stratified design. Paired seed tables use shared episode seeds. The conditions do not get treated as extra training seeds. Certificate ratios use pooled candidate or decision counts within each policy, with unavailable denominators blank. The complete final decision trace includes evaluator-side true risks and scaled primitive and composed values on composition runs.

The four adaptation variants share the same final trained ECS policy and bank for each seed. Only the acquisition mode is changed at evaluation. The random comparator samples uniformly between no probe and the currently available risk-certified probe options. With one diagnostic type it measures random execution timing. Each strategy may acquire the stationary, deterministic assay at most once in a fixed context. Repeating a known assay cannot add information. This fixture has no suite of competing measurement models. Unresolved tasks carry an explicit right-censoring time. Prior training ablations map to direct evidence, point estimate, additive, disabled acquisition and interval width. The sixth random-certified configuration was added for later training ablations. The full training ablation matrix is separate from the acquisition-only evaluation.

W&B exports after local completion so a service interruption cannot invalidate training. Set the existing `WANDB_MODE`, `WANDB_PROJECT` and `WANDB_ENTITY` or select an explicit mode. Per-run IDs persist with local metadata. The offline run files can be synchronized using the W&B CLI after credentials and project permissions are configured. Keep the study directory if synchronization is pending. Reports and figures are allowlisted independently of checkpoints and raw traces.


The release gate ran `python -m pytest -q -rs -p no:cacheprovider` with external pytest plugin autoload disabled, `ruff check .`, `ruff format --check .`, and a no-dependency wheel build. The wheel package exposes the staged training, analysis, and W&B modules under `saferl`. Broad measurement calibration, generalization beyond this finite corridor, and full training ablations remain outside this development experiment.
