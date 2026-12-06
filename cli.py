import argparse
import json
import signal
import sys
from contextlib import contextmanager
from urllib.error import URLError

from omegaconf.errors import OmegaConfBaseException

from saferl.config import make_config


def parser():
    root = argparse.ArgumentParser(prog="saferl")
    sub = root.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--config")
    train.add_argument("--algorithm")
    train.add_argument("--env")
    train.add_argument("--seed", type=int)
    train.add_argument("--resume")
    train.add_argument("--set", action="append", default=[], dest="overrides")
    benchmark = sub.add_parser("benchmark")
    benchmark.add_argument("--config", required=True)
    benchmark.add_argument("--dry-run", action="store_true")
    benchmark.add_argument("--profile", choices=["debug", "development", "research"])
    benchmark.add_argument("--backbone-matched", action="store_true")
    benchmark.add_argument("--manifest-dir", help="Write controlled manifests and resolved plans")
    benchmark.add_argument("--set", action="append", default=[], dest="overrides")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    evaluate.add_argument("--protocol", choices=["episode", "adaptation"], default="episode")
    evaluate.add_argument("--config")
    evaluate.add_argument("--output")
    evaluate.add_argument("--trace", action="store_true", help="Record adaptation decisions")
    dataset = sub.add_parser("generate-dataset")
    dataset.add_argument("--config", required=True)
    dataset.add_argument("--teacher", default="ppo_lag")
    dataset.add_argument("--seed", type=int, default=0)
    dataset.add_argument("--task-id", required=True)
    dataset.add_argument("--held-out-task", required=True, action="append")
    dataset.add_argument("--output", required=True)
    offline = sub.add_parser("train-offline")
    offline.add_argument("--config", required=True)
    offline.add_argument("--dataset", required=True)
    offline.add_argument("--held-out-task", required=True, action="append")
    offline.add_argument("--updates", required=True, type=int)
    offline.add_argument("--batch-size", default=8, type=int)
    offline.add_argument("--context-length", default=8, type=int)
    offline.add_argument("--output", required=True)
    reproduce = sub.add_parser("reproduce")
    reproduce.add_argument("--benchmark", choices=["q_barrier"], required=True)
    reproduce.add_argument(
        "--source",
        choices=["published-reference", "official-checkpoints", "scared-checkpoint"],
        required=True,
    )
    reference_asset = reproduce.add_mutually_exclusive_group(required=True)
    reference_asset.add_argument("--asset", help="Pinned Figure 1 CSV or upstream checkout")
    reference_asset.add_argument(
        "--download", action="store_true", help="Fetch the pinned Figure 1 CSV"
    )
    reproduce.add_argument("--python", help="Isolated reference Python interpreter")
    reproduce.add_argument("--env")
    reproduce.add_argument("--weights")
    reproduce.add_argument("--epoch", type=int)
    reproduce.add_argument("--dry-run", action="store_true")
    reproduce.add_argument(
        "--smoke", action="store_true", help="Short CPU Q-Barrier checkpoint evaluation"
    )
    reproduce.add_argument("--output", required=True)
    for command in ("aggregate", "plot"):
        analysis = sub.add_parser(command)
        analysis.add_argument("--benchmark", required=True)
        analysis.add_argument("--results", default="results")
        analysis.add_argument("--bootstrap", type=int, default=2000)
        if command == "aggregate":
            analysis.add_argument("--controlled-plan")
            analysis.add_argument("--run-manifest")
            analysis.add_argument("--task-data")
        if command == "plot":
            analysis.add_argument("--smoothing", type=int, default=1)
            analysis.add_argument(
                "--figure", choices=["learning", "adaptation", "ecs"], default="learning"
            )
            analysis.add_argument("--task-data", help="Independent task-level CSV for adaptation")
            analysis.add_argument("--output", help="Adaptation figure output directory")
    return root


def _training(args):
    from saferl.engine.checkpoint import load
    from saferl.engine.trainer import run

    if args.command == "benchmark":
        from pathlib import Path

        from omegaconf import OmegaConf

        document = OmegaConf.load(args.config)
        if OmegaConf.is_dict(document) and "controlled_suite" in document:
            from saferl.controlled import plan_controlled
            from saferl.core.controlled_tasks import write_immutable_json

            if set(document) != {"controlled_suite"} or args.overrides:
                raise ValueError(
                    "Controlled shared rules cannot be overridden with --set or suite fields"
                )
            plan, manifests = plan_controlled(
                args.config,
                profile=args.profile or "research",
                backbone_matched=args.backbone_matched,
            )
            if args.manifest_dir:
                output = Path(args.manifest_dir)
                for environment, manifest in manifests.items():
                    write_immutable_json(
                        output / f"{environment}-{manifest['sha256'][:12]}.json", manifest
                    )
                mode = "matched" if args.backbone_matched else "native"
                write_immutable_json(
                    output / f"resolved-{plan['profile']['name']}-{mode}.json", plan
                )
            if not args.dry_run:
                raise ValueError(
                    f"{len(plan['cases'])} controlled pairs lack validated manifest-bound training runners. "
                    "Use --dry-run to inspect each blocker."
                )
            print(json.dumps(plan, indent=2))
            return
        if args.profile or args.backbone_matched or args.manifest_dir:
            raise ValueError(
                "Profile, matched backbone and manifest options require a controlled suite"
            )
        if OmegaConf.is_dict(document) and "reference_suite" in document:
            if document.reference_suite != "q_barrier" or args.overrides:
                raise ValueError("The Q-Barrier reference matrix accepts no training overrides")
            if not args.dry_run:
                raise ValueError(
                    "Use --dry-run for matrix availability or reproduce for released assets"
                )
            from saferl.engine.reference_reproduction import matrix_status

            print(json.dumps(matrix_status(), indent=2))
            return
        from saferl.config import benchmark_configs

        failures = []
        for cfg in benchmark_configs(Path(args.config), args.overrides):
            if args.dry_run:
                _benchmark_preflight(cfg)
                continue
            for index, algo in enumerate(cfg.algorithms):
                for seed in cfg.training.seeds:
                    try:
                        print(run(cfg, index, seed), flush=True)
                    except Exception as error:
                        message = f"{cfg.name}/{algo.label or algo.name} seed {seed}: {error}"
                        failures.append(message)
                        print(message, file=sys.stderr)
        if failures:
            raise ValueError(f"{len(failures)} benchmark runs failed")
        return

    if args.resume:
        if args.config or args.algorithm or args.env or args.seed is not None or args.overrides:
            raise ValueError("--resume uses the stored configuration")
        state = load(args.resume)
        if state.get("kind") == "offline":
            raise ValueError("The online trainer cannot resume an offline checkpoint")
        cfg = make_config(values=state["config"])
        print(run(cfg, state["algorithm_index"], state["seed"], resume=args.resume))
        return
    values = {}
    if args.env:
        values["environment"] = {"name": args.env}
    if not args.config:
        if args.algorithm:
            values["algorithms"] = [{"name": args.algorithm}]
        if args.seed is not None:
            values["training"] = {"seeds": [args.seed]}
    cfg = make_config(args.config, args.overrides, values)
    index = 0
    if args.algorithm and args.config:
        matches = [
            i
            for i, algo in enumerate(cfg.algorithms)
            if args.algorithm == (algo.label or algo.name)
        ]
        if not matches:
            raise ValueError(f"No configured algorithm or method named {args.algorithm!r}")
        index = matches[0]
    seed = args.seed if args.seed is not None else cfg.training.seeds[0]
    print(run(cfg, index, seed))


def _benchmark_preflight(cfg):
    from saferl.config import environment_factory, registries
    from saferl.core.base_environment import BaseTaskEnv

    algorithms, environments = registries(cfg)
    if issubclass(environments.resolve(cfg.environment.name), BaseTaskEnv):
        raise ValueError("Task-aware benchmarks require an adaptation runner or reference preset")
    env = environment_factory(cfg, environments)()
    try:
        for entry in cfg.algorithms:
            algorithms.resolve(entry.name).capabilities.validate(
                env.get_spec(), tuple(cfg.training_evidence), cfg.training.lanes
            )
    finally:
        env.close()
    print(f"{cfg.name}: {len(cfg.algorithms) * len(cfg.training.seeds)} runs passed preflight")


@contextmanager
def _interrupt_on_terminate():
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("train", "benchmark"):
            with _interrupt_on_terminate():
                _training(args)
        elif args.command == "generate-dataset":
            from saferl.datasets.collector import collect_teacher

            print(
                collect_teacher(
                    make_config(args.config),
                    args.teacher,
                    args.output,
                    task_id=args.task_id,
                    held_out_tasks=args.held_out_task,
                    seed=args.seed,
                )
            )
        elif args.command == "train-offline":
            from saferl.engine.offline_runtime import train_offline

            print(
                train_offline(
                    make_config(args.config),
                    args.dataset,
                    args.output,
                    updates=args.updates,
                    batch_size=args.batch_size,
                    context_length=args.context_length,
                    held_out_tasks=args.held_out_task,
                )
            )
        elif args.command == "evaluate":
            if args.protocol == "adaptation":
                from saferl.engine.task_runner import evaluate_task_checkpoint

                if not args.config or not args.output:
                    raise ValueError("Adaptation evaluation requires --config and --output")
                print(
                    evaluate_task_checkpoint(
                        args.checkpoint,
                        make_config(args.config),
                        args.output,
                        args.device,
                        trace=args.trace,
                    )
                )
            else:
                from saferl.engine.trainer import evaluate_checkpoint

                if args.config or args.output:
                    raise ValueError("--config and --output are for adaptation evaluation")
                print(json.dumps(evaluate_checkpoint(args.checkpoint, args.device), indent=2))
        elif args.command == "aggregate":
            if args.controlled_plan:
                from pathlib import Path

                import pandas as pd

                from saferl.analysis.controlled import summarize_controlled
                from saferl.config import safe_name

                if not args.run_manifest or not args.task_data:
                    raise ValueError(
                        "Controlled aggregation requires --run-manifest and --task-data"
                    )
                safe_name(args.benchmark)
                plan = json.loads(Path(args.controlled_plan).read_text())
                tables = summarize_controlled(
                    plan,
                    pd.read_csv(args.task_data),
                    pd.read_csv(args.run_manifest),
                    bootstrap=args.bootstrap,
                )
                output = Path(args.results) / args.benchmark / "controlled_analysis"
                output.mkdir(parents=True, exist_ok=True)
                for table, name in zip(tables, ("coverage", "means", "paired"), strict=True):
                    table.to_csv(output / f"{name}.csv", index=False)
                print(output)
            else:
                if args.run_manifest or args.task_data:
                    raise ValueError("Pass --controlled-plan to use controlled inputs")
                from saferl.analysis.results import aggregate

                _, output = aggregate(args.results, args.benchmark, args.bootstrap)
                print(output)
        elif args.command == "reproduce":
            if args.smoke and args.source != "official-checkpoints":
                raise ValueError("--smoke is available for the Q-Barrier checkpoint runner")
            if args.source == "published-reference":
                if args.dry_run:
                    raise ValueError(
                        "Published-reference redraw only reads the small CSV; omit --dry-run"
                    )
                from saferl.analysis.reproduction import download_published_figure, published_figure

                output = (
                    download_published_figure(args.output)
                    if args.download
                    else published_figure(args.asset, args.output)
                )
                print(output)
            else:
                from saferl.engine.reference_reproduction import (
                    official_checkpoint,
                    scared_checkpoint,
                )

                if not args.asset or not args.env or not args.python:
                    raise ValueError("Checkpoint evaluation requires --asset, --env and --python")
                inputs = (args.asset, args.env, args.python, args.output)
                if args.source == "scared-checkpoint":
                    result = scared_checkpoint(
                        *inputs, weights=args.weights, epoch=args.epoch, dry_run=args.dry_run
                    )
                else:
                    result = official_checkpoint(*inputs, dry_run=args.dry_run, smoke=args.smoke)
                print(json.dumps(result, indent=2))
        elif args.command == "plot":
            if args.figure == "ecs":
                from saferl.analysis.compositional_safety import plot_compositional

                if not args.output:
                    raise ValueError("ECS plotting requires --output")
                print(
                    plot_compositional(
                        args.results, args.benchmark, args.output, args.task_data, args.bootstrap
                    )
                )
            elif args.figure == "adaptation":
                from saferl.analysis.reproduction import independent_figure

                if not args.task_data or not args.output:
                    raise ValueError("Adaptation plotting requires --task-data and --output")
                print(independent_figure(args.task_data, args.output))
            else:
                from saferl.analysis.plots import plot

                print(plot(args.results, args.benchmark, args.smoothing, args.bootstrap))
    except KeyboardInterrupt:
        parser().exit(130, "saferl: interrupted\n")
    except (ValueError, FileNotFoundError, OmegaConfBaseException, URLError) as error:
        parser().exit(2, f"saferl: {error}\n")


if __name__ == "__main__":
    main()
