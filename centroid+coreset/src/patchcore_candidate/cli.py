"""Run or aggregate the centroid coreset pilot using precomputed patch caches."""

import argparse
import json
import sys
from pathlib import Path

from .report import build_report
from .runner import reevaluate_predictions, run_experiment
from .selection import ExperimentConfig


def _config(path, seed=None):
    config = ExperimentConfig()
    if path is not None:
        config = ExperimentConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    if seed is not None:
        config.seed = seed
    return config.validate()


def _run(cache, output, config):
    return run_experiment(
        cache / "build.npz", cache / "calibration.npz", cache / "test.npz", output, config
    )


def parser():
    root = argparse.ArgumentParser(
        prog="pc-candidate",
        description="Fit a centroid-seeded FP16 coreset on normal feature caches.",
        epilog=(
            "Cache inputs are build.npz, calibration.npz and test.npz. "
            "Use FeatureCache to export frozen feature grids and aligned test masks."
        ),
    )
    commands = root.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Fit and evaluate one category")
    sweep = commands.add_parser("sweep", help="Repeat algorithm seeds for one category")
    for command in (run, sweep):
        command.add_argument("--cache", type=Path, required=True)
        command.add_argument("--config", type=Path)
        command.add_argument("--out", type=Path, required=True)
    run.add_argument("--seed", type=int)
    sweep.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    report = commands.add_parser("report", help="Aggregate completed runs")
    report.add_argument("--runs", type=Path, nargs="+", required=True)
    report.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Score archived predictions with the evaluator")
    evaluate.add_argument("--predictions", type=Path, required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "run":
            rows = _run(args.cache, args.out, _config(args.config, args.seed))
            print(f"Evaluated {len(rows)} models. Results: {args.out / 'metrics.csv'}")
        elif args.command == "sweep":
            if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
                raise ValueError("Seeds must be unique nonnegative integers")
            if args.out.exists() and any(args.out.iterdir()):
                raise ValueError("Sweep output must be empty; choose a new --out")
            runs = []
            for seed in args.seeds:
                run = args.out / f"seed_{seed}"
                _run(args.cache, run, _config(args.config, seed))
                runs.append(run)
                print(f"Completed algorithm seed {seed}")
            build_report(runs, args.out / "report")
        elif args.command == "report":
            build_report(args.runs, args.out)
        else:
            print(json.dumps(reevaluate_predictions(args.predictions), indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0
