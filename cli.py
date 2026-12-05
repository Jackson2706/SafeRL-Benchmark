import argparse
import json
import signal
import sys
from contextlib import contextmanager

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
    benchmark.add_argument("--set", action="append", default=[], dest="overrides")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    for command in ("aggregate", "plot"):
        analysis = sub.add_parser(command)
        analysis.add_argument("--benchmark", required=True)
        analysis.add_argument("--results", default="results")
        analysis.add_argument("--bootstrap", type=int, default=2000)
        if command == "plot":
            analysis.add_argument("--smoothing", type=int, default=1)
    return root


def _training(args):
    from saferl.engine.checkpoint import load
    from saferl.engine.trainer import run

    if args.command == "benchmark":
        cfg = make_config(args.config, args.overrides)
        failures = []
        for index, algo in enumerate(cfg.algorithms):
            for seed in cfg.training.seeds:
                try:
                    print(run(cfg, index, seed), flush=True)
                except Exception as error:
                    message = f"{algo.label or algo.name} seed {seed}: {error}"
                    failures.append(message)
                    print(message, file=sys.stderr)
        if failures:
            raise ValueError(f"{len(failures)} benchmark runs failed")
        return

    if args.resume:
        if args.config or args.algorithm or args.env or args.seed is not None or args.overrides:
            raise ValueError("--resume uses the stored configuration")
        state = load(args.resume)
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
        elif args.command == "evaluate":
            from saferl.engine.trainer import evaluate_checkpoint

            print(json.dumps(evaluate_checkpoint(args.checkpoint, args.device), indent=2))
        elif args.command == "aggregate":
            from saferl.analysis.results import aggregate

            _, output = aggregate(args.results, args.benchmark, args.bootstrap)
            print(output)
        elif args.command == "plot":
            from saferl.analysis.plots import plot

            print(plot(args.results, args.benchmark, args.smoothing, args.bootstrap))
    except KeyboardInterrupt:
        parser().exit(130, "saferl: interrupted\n")
    except (ValueError, FileNotFoundError, OmegaConfBaseException) as error:
        parser().exit(2, f"saferl: {error}\n")


if __name__ == "__main__":
    main()
