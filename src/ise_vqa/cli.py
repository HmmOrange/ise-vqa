"""The `ise-vqa` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .benchmarks import list_benchmarks, load_questions_file, benchmark_path
from .errors import UserError
from .project import Project
from .resolve import list_evaluators, list_models, list_pipelines, load_evaluator
from .run import LATEST, RunOptions, continue_run, score_run, start_run

EPILOG_RUN = """selection (pick one; leave out to run every question):
  --ids 42 | 10-50 | 3,7,19 | 1-5,9,20-25    ranges include both ends
  --ids-file FILE                            one id, range or list per line
  --subset NAME                              configs/subsets/<benchmark>/NAME.txt
  --limit N                                  only the first N (after the above)

evaluators:
  --evaluator exact_match --evaluator llm_judge@gpt4o
  '@<model profile>' picks the model of an evaluator that uses one.
  Without --evaluator, configs/benchmarks/<benchmark>.yaml decides.

examples:
  ise-vqa run --pipeline dummy --benchmark nextqa --ids 0-99
  ise-vqa run --continue                    continue the latest run
  ise-vqa run --continue outputs/dummy/nextqa/2026-12-15_10-00-00
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ise-vqa", description="Benchmark runner for video QA pipelines.")
    parser.add_argument("--version", action="version", version=f"ise-vqa {__version__}")
    parser.add_argument("--config", help="local config file (default: configs/config.yaml)")
    parser.add_argument("--root", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser(
        "run",
        help="run a pipeline on a benchmark, or continue a run",
        epilog=EPILOG_RUN,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run.add_argument("--pipeline", help="pipeline name (configs/pipelines/<name>.yaml)")
    run.add_argument("--benchmark", help="benchmark name (data/questions/normalized/<name>.json)")
    selection = run.add_mutually_exclusive_group()
    selection.add_argument("--ids", help=argparse.SUPPRESS)
    selection.add_argument("--ids-file", help=argparse.SUPPRESS)
    selection.add_argument("--subset", help=argparse.SUPPRESS)
    run.add_argument("--limit", type=int, help=argparse.SUPPRESS)
    run.add_argument("--repeats", type=int, default=1, help="run the selection N times (default 1)")
    run.add_argument("--workers", type=int, help="adapter processes at once (default: run.workers in config, or 1)")
    run.add_argument("--run-name", help="run folder name instead of the timestamp")
    run.add_argument("--evaluator", action="append", dest="evaluators", metavar="NAME[@MODEL]", help=argparse.SUPPRESS)
    run.add_argument(
        "--continue",
        dest="continue_run",
        nargs="?",
        const=LATEST,
        metavar="RUN",
        help="continue a run: a run folder, or the latest run (of --pipeline/--benchmark if given)",
    )

    score = sub.add_parser("score", help="recompute metrics of a run from its saved predictions")
    score.add_argument("run", nargs="?", default=LATEST, help="run folder (default: the latest run)")
    score.add_argument(
        "--evaluator",
        action="append",
        dest="evaluators",
        metavar="NAME[@MODEL]",
        help="evaluators to use (default: the run's). Repeat to use several.",
    )

    sub.add_parser("list", help="list benchmarks, pipelines, evaluators and model profiles")

    validate = sub.add_parser("validate", help="check a normalized benchmark file")
    validate.add_argument("benchmark", help="benchmark name or path to a .json file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        project = Project.load(root=args.root, config_path=args.config)
        if args.command == "run":
            return _run(project, args)
        if args.command == "score":
            return score_run(project, args.run, args.evaluators)
        if args.command == "list":
            return _list(project)
        if args.command == "validate":
            return _validate(project, args.benchmark)
    except UserError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0


def _run(project: Project, args: argparse.Namespace) -> int:
    opts = RunOptions(
        pipeline=args.pipeline,
        benchmark=args.benchmark,
        ids=args.ids,
        ids_file=args.ids_file,
        subset=args.subset,
        limit=args.limit,
        repeats=args.repeats,
        workers=args.workers,
        run_name=args.run_name,
        evaluators=args.evaluators,
    )
    if args.continue_run:
        given = [
            flag
            for flag, value in (
                ("--ids", args.ids),
                ("--ids-file", args.ids_file),
                ("--subset", args.subset),
                ("--limit", args.limit),
                ("--run-name", args.run_name),
                ("--evaluator", args.evaluators),
                ("--repeats", args.repeats if args.repeats != 1 else None),
            )
            if value
        ]
        if given:
            raise UserError(
                f"{', '.join(given)} can't be used with --continue: a continued run keeps its own settings"
            )
        return continue_run(project, args.continue_run, opts)
    return start_run(project, opts)


def _list(project: Project) -> int:
    def show(title: str, items: list[str]) -> None:
        print(f"{title}:")
        for item in items or ["(none)"]:
            print(f"  {item}")

    show("Benchmarks (data/questions/normalized/)", list_benchmarks(project))
    show("Pipelines (configs/pipelines/)", list_pipelines(project))
    evaluators = []
    for name in list_evaluators(project):
        try:
            spec = load_evaluator(project, name)
            detail = f"type {spec['type']}" + (f", model {spec['model']}" if spec["model"] else "")
        except UserError as exc:
            detail = f"not usable: {str(exc).splitlines()[0]}"
        evaluators.append(f"{name:<20} {detail}")
    show("Evaluators (configs/evaluators/)", evaluators)
    show(f"Model profiles ({project.config_label})", list_models(project))
    return 0


def _validate(project: Project, benchmark: str) -> int:
    path = Path(benchmark) if benchmark.endswith(".json") else benchmark_path(project, benchmark)
    if not path.is_file():
        raise UserError(f"File not found: {path}")
    questions = load_questions_file(path)
    counts: dict[str, int] = {}
    for question in questions:
        counts[question["type"]] = counts.get(question["type"], 0) + 1
    no_answer = sum(1 for question in questions if question.get("answer") is None)
    by_type = ", ".join(f"{qtype} {count}" for qtype, count in sorted(counts.items()))
    print(f"OK: {len(questions)} questions ({by_type}); {no_answer} without a published answer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
