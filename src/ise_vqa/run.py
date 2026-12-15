"""Starting, continuing and re-scoring runs."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from .benchmarks import benchmark_path, file_sha256, load_benchmark
from .config import redact
from .errors import UserError
from .ids import parse_ids, read_ids_file, select_questions
from .jsonio import read_json, write_json_atomic, write_yaml
from .project import Project
from .reports import write_scores_csv
from .resolve import default_evaluators, load_evaluator, resolve_run_config
from .resources import DEFAULT_INTERVAL_S, ResourceTracker
from .scoring import build_evaluators, score_predictions

log = logging.getLogger("ise_vqa")

LATEST = "latest"
PROTOCOL_VERSION = 1  # must match adapters/adapter_kit.py
STATUSES = ("ok", "unparsed", "pipeline_error", "infra_error")
POLL_INTERVAL_S = 1.0


@dataclass
class RunOptions:
    pipeline: str | None = None
    benchmark: str | None = None
    ids: str | None = None
    ids_file: str | None = None
    subset: str | None = None
    limit: int | None = None
    repeats: int = 1
    workers: int | None = None
    run_name: str | None = None
    evaluators: list[str] | None = None


# --- public entry points -------------------------------------------------------


def start_run(project: Project, opts: RunOptions) -> int:
    if not opts.pipeline or not opts.benchmark:
        raise UserError("--pipeline and --benchmark are required to start a run")
    if opts.repeats < 1:
        raise UserError("--repeats must be at least 1")
    workers = opts.workers or int((project.config.get("run") or {}).get("workers", 1))
    if workers < 1:
        raise UserError("--workers must be at least 1")

    questions = load_benchmark(project, opts.benchmark)
    selected = select_questions(questions, _selected_ids(project, opts), opts.limit)
    evaluator_refs = opts.evaluators or default_evaluators(project, opts.benchmark)
    run_config = resolve_run_config(project, opts.pipeline, evaluator_refs)

    run_dir = _new_run_dir(project, opts.pipeline, opts.benchmark, opts.run_name)
    # Key order is the order in summary.json: results first, bookkeeping last.
    summary = {
        "status": "running",
        "average": {},
        "repeats": [],
        "run": {
            "pipeline": opts.pipeline,
            "benchmark": opts.benchmark,
            "evaluators": evaluator_refs,
            "repeats": opts.repeats,
            "workers": workers,
            "selection": {"ids": opts.ids, "ids_file": opts.ids_file, "subset": opts.subset, "limit": opts.limit},
            "question_ids": [question["id"] for question in selected],
        },
        "created_at": _now(),
        "sessions": [],
        "pipeline_source": pipeline_source(project, opts.pipeline),
        "benchmark_sha256": file_sha256(benchmark_path(project, opts.benchmark)),
    }
    write_yaml(run_dir / "config.yaml", redact(run_config))
    # Adapters never see ground-truth answers.
    write_json_atomic(run_dir / "input.json", [_without_answer(question) for question in selected])
    _save_summary(run_dir, summary)
    print(f"Run folder: {run_dir}")
    return _execute(project, run_dir, summary, run_config, workers)


def continue_run(project: Project, which: str | None, opts: RunOptions) -> int:
    run_dir = find_run_dir(project, which, opts.pipeline, opts.benchmark)
    summary = read_json(run_dir / "summary.json")
    spec = summary["run"]
    run_config = resolve_run_config(project, spec["pipeline"], spec["evaluators"])
    _check_unchanged(project, run_dir, summary, run_config)
    workers = opts.workers or int(spec.get("workers", 1))
    print(f"Continuing run: {run_dir}")
    return _execute(project, run_dir, summary, run_config, workers)


def score_run(project: Project, which: str | None, evaluator_refs: list[str] | None) -> int:
    run_dir = find_run_dir(project, which, None, None)
    summary = read_json(run_dir / "summary.json")
    spec = summary["run"]
    _setup_logging(run_dir)
    _warn_if_benchmark_changed(project, summary)
    specs = [load_evaluator(project, ref) for ref in (evaluator_refs or spec["evaluators"])]
    evaluators = build_evaluators(project, specs)
    selected = _selected_questions(project, spec)
    scored_any = False
    for repeat in range(1, int(spec["repeats"]) + 1):
        predictions = _read_predictions(run_dir / f"predictions_{repeat}.json")
        missing = len(selected) - len(predictions)
        if not predictions or missing:
            print(f"Repeat {repeat}: skipped, {missing} question(s) have no prediction yet")
            continue
        metrics = _score_repeat(run_dir, repeat, selected, predictions, evaluators)
        _repeat_entry(summary, repeat)["metrics"] = {key: value["summary"] for key, value in metrics.items()}
        scored_any = True
    summary["average"] = _averages(summary["repeats"])
    _save_summary(run_dir, summary)
    _close_logging()
    if not scored_any:
        raise UserError("Nothing was scored: no repeat of this run is complete")
    _print_results(run_dir, summary)
    return 0


def find_run_dir(project: Project, which: str | None, pipeline: str | None, benchmark: str | None) -> Path:
    """A run folder by path or name, or the latest run (optionally of a pipeline/benchmark)."""
    if which and which != LATEST:
        candidates = [Path(which), project.outputs_dir / which]
        if pipeline and benchmark:
            candidates.append(project.outputs_dir / pipeline / benchmark / which)
        for candidate in candidates:
            candidate = candidate if candidate.is_absolute() else Path.cwd() / candidate
            if candidate.is_file():
                candidate = candidate.parent
            if (candidate / "summary.json").is_file():
                return candidate.resolve()
        raise UserError(f"No run folder found at '{which}' (a run folder contains summary.json)")

    pattern = f"{pipeline or '*'}/{benchmark or '*'}/*/summary.json"
    found = list(project.outputs_dir.glob(pattern))
    if not found:
        raise UserError(f"No runs found in {project.outputs_dir} matching {pattern}")

    def created(path: Path) -> str:
        try:
            return str(read_json(path).get("created_at", ""))
        except (OSError, json.JSONDecodeError):
            return ""

    return max(found, key=created).parent.resolve()


def pipeline_source(project: Project, pipeline: str) -> dict[str, Any] | None:
    """The pipeline submodule's commit, and whether it has local changes."""
    directory = project.pipelines_dir / pipeline
    if not (directory / ".git").exists():
        return None
    try:
        commit = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(directory), "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "dirty": bool(status.strip())}


# --- one run ---------------------------------------------------------------------


def _execute(
    project: Project, run_dir: Path, summary: dict[str, Any], run_config: dict[str, Any], workers: int
) -> int:
    _setup_logging(run_dir)
    spec = summary["run"]
    session = {"command": _command_line(), "started_at": _now(), "finished_at": None, "workers": workers}
    summary["sessions"].append(session)
    summary["status"] = "running"
    _save_summary(run_dir, summary)
    log.info("session started: %s", session["command"])

    selected = _selected_questions(project, spec)
    evaluators = None
    status = "completed"
    try:
        for repeat in range(1, int(spec["repeats"]) + 1):
            result, ran_new = _run_repeat(project, run_dir, run_config, spec, repeat, workers)
            predictions = _read_predictions(run_dir / f"predictions_{repeat}.json")
            entry = _repeat_entry(summary, repeat)
            entry.update(_repeat_stats(predictions, len(selected)))
            if result != "completed":
                status = result
                break
            if ran_new or not (run_dir / f"metrics_{repeat}.json").exists():
                if evaluators is None:
                    evaluators = build_evaluators(project, run_config["evaluators"])
                print(f"Repeat {repeat}: scoring")
                metrics = _score_repeat(run_dir, repeat, selected, predictions, evaluators)
                entry["metrics"] = {key: value["summary"] for key, value in metrics.items()}
            _save_summary(run_dir, summary)
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        session["finished_at"] = _now()
        session["status"] = status
        summary["status"] = status
        summary["average"] = _averages(summary["repeats"])
        _save_summary(run_dir, summary)
        log.info("session finished: %s", status)
        _close_logging()

    if status == "completed":
        _print_results(run_dir, summary)
        infra = sum(entry["counts"].get("infra_error", 0) for entry in summary["repeats"])
        if infra:
            print(
                f"\n{infra} question(s) failed for infrastructure reasons and counted as wrong. "
                f"Rerun them with: ise-vqa run --continue \"{run_dir}\""
            )
        return 0
    if status == "interrupted":
        print(f"\nInterrupted. Finished questions are saved. Continue with: ise-vqa run --continue \"{run_dir}\"")
        return 130
    print(
        f"\nThe run is incomplete: some questions have no prediction (see {run_dir / 'logs'}).\n"
        f"Continue with: ise-vqa run --continue \"{run_dir}\""
    )
    return 1


def _run_repeat(
    project: Project, run_dir: Path, run_config: dict[str, Any], spec: dict[str, Any], repeat: int, workers: int
) -> tuple[str, bool]:
    """Run the adapter on every question of this repeat that still needs it.

    Returns the repeat's status (completed / incomplete / interrupted) and whether
    any question was run.
    """
    ids = list(spec["question_ids"])
    pred_path = run_dir / f"predictions_{repeat}.json"
    existing = {p["id"]: p for p in _read_predictions(pred_path)}
    existing.update(_collect_parts(run_dir, repeat, delete=True))
    _save_predictions(pred_path, existing, ids)

    todo = [qid for qid in ids if qid not in existing or existing[qid]["status"] == "infra_error"]
    if not todo:
        return "completed", False
    print(f"Repeat {repeat}: {len(todo)} question(s) to run ({len(ids) - len(todo)} already done)")

    shards = [todo[k::workers] for k in range(min(workers, len(todo)))]
    procs: list[tuple[int, subprocess.Popen, Any]] = []
    interrupted = False
    interval_s = (project.config.get("run") or {}).get("resource_interval_s", DEFAULT_INTERVAL_S)
    tracker = ResourceTracker(run_dir, repeat, float(interval_s))
    try:
        for worker, shard in enumerate(shards):
            procs.append(_launch_worker(project, run_dir, run_config, repeat, worker, len(shards), shard))
        tracker.start([proc.pid for _, proc, _ in procs])
        done_before = len(ids) - len(todo)
        last_shown = -1
        while any(proc.poll() is None for _, proc, _ in procs):
            time.sleep(POLL_INTERVAL_S)
            done = done_before + sum(len(p) for p in _collect_parts(run_dir, repeat, delete=False, grouped=True))
            if done != last_shown:
                _show_progress(repeat, done, len(ids))
                last_shown = done
        done = done_before + sum(len(p) for p in _collect_parts(run_dir, repeat, delete=False, grouped=True))
        if done != last_shown:
            _show_progress(repeat, done, len(ids))
        if sys.stdout.isatty():
            print()
    except KeyboardInterrupt:
        interrupted = True
        print()
        for _, proc, _ in procs:
            if proc.poll() is None:
                proc.terminate()
        for _, proc, _ in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    finally:
        tracker.stop()
        for worker, proc, log_file in procs:
            log_file.close()
            if proc.returncode not in (0, None) and not interrupted:
                log.warning("adapter worker %d exited with code %s; see %s", worker, proc.returncode, log_file.name)
                print(f"Adapter worker {worker} exited with code {proc.returncode}; see {log_file.name}")
        for record in _collect_parts(run_dir, repeat, delete=True).values():
            existing[record["id"]] = record
        _save_predictions(pred_path, existing, ids)

    if interrupted:
        return "interrupted", True
    if any(qid not in existing for qid in ids):
        return "incomplete", True
    return "completed", True


def _launch_worker(
    project: Project,
    run_dir: Path,
    run_config: dict[str, Any],
    repeat: int,
    worker: int,
    n_workers: int,
    question_ids: list[int],
) -> tuple[int, subprocess.Popen, Any]:
    pipeline = run_config["pipeline"]
    script = project.adapters_dir / pipeline["adapter"] / "adapter.py"
    pipeline_root = project.pipelines_dir / pipeline["name"]
    job = {
        "protocol": PROTOCOL_VERSION,
        "input_path": str(run_dir / "input.json"),
        "question_ids": question_ids,
        "output_path": str(_part_path(run_dir, repeat, worker)),
        "artifacts_dir": str(run_dir / "artifacts" / f"repeat_{repeat}"),
        "videos_root": str(project.videos_dir),
        "pipeline_root": str(pipeline_root),
        "params": pipeline["params"],
        # Secrets go to the adapter through stdin, never to disk.
        "models": {role: run_config["models"][profile] for role, profile in pipeline["models"].items()},
        "repeat": repeat,
        "worker": worker,
        "workers": n_workers,
    }
    environment = run_config["environment"]
    env = dict(os.environ)
    env.update(environment["env"])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(project.adapters_dir), env.get("PYTHONPATH")]))
    env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    env["ISE_VQA_WORKER"] = str(worker)

    log_name = "adapter.log" if n_workers == 1 else f"adapter_w{worker}.log"
    log_file = open(run_dir / "logs" / log_name, "ab")  # noqa: SIM115 - closed by the caller
    log_file.write(f"\n=== {_now()} repeat {repeat}, worker {worker}, {len(question_ids)} question(s) ===\n".encode())
    log_file.flush()
    command = [*environment["command"], str(script)]
    cwd = pipeline_root if pipeline_root.is_dir() else project.root
    log.info("worker %d: %s (cwd %s)", worker, command, cwd)
    try:
        proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=log_file, stderr=subprocess.STDOUT, cwd=cwd, env=env
        )
    except OSError as exc:
        log_file.close()
        raise UserError(f"Could not start the adapter with {command}: {exc}") from exc
    assert proc.stdin is not None
    try:
        proc.stdin.write(json.dumps(job, ensure_ascii=False).encode("utf-8"))
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass  # the adapter exited early; its log says why
    return worker, proc, log_file


# --- predictions files -------------------------------------------------------


def _part_path(run_dir: Path, repeat: int, worker: int) -> Path:
    return run_dir / f"predictions_{repeat}.part{worker}.json"


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    for attempt in range(20):  # Windows: the adapter may be replacing the file
        try:
            return read_json(path)
        except PermissionError:
            time.sleep(0.05)
        except json.JSONDecodeError:
            return []
    return []


def _collect_parts(run_dir: Path, repeat: int, delete: bool, grouped: bool = False) -> Any:
    parts = sorted(run_dir.glob(f"predictions_{repeat}.part*.json"))
    loaded = [_read_predictions(path) for path in parts]
    if delete:
        for path in parts:
            path.unlink(missing_ok=True)
    if grouped:
        return loaded
    return {record["id"]: record for records in loaded for record in records}


def _save_predictions(path: Path, by_id: dict[int, dict[str, Any]], ids: list[int]) -> None:
    write_json_atomic(path, [by_id[qid] for qid in ids if qid in by_id])


# --- scoring and summaries -------------------------------------------------------


def _score_repeat(
    run_dir: Path, repeat: int, questions: list[dict[str, Any]], predictions: list[dict[str, Any]], evaluators: list
) -> dict[str, Any]:
    path = run_dir / f"metrics_{repeat}.json"
    metrics = read_json(path) if path.is_file() else {}
    for evaluator in evaluators:
        log.info("repeat %d: scoring with %s", repeat, evaluator.key)
        metrics[evaluator.key] = score_predictions(questions, predictions, evaluator)
    write_json_atomic(path, metrics)
    return metrics


def _save_summary(run_dir: Path, summary: dict[str, Any]) -> None:
    """Write summary.json and scores.csv, which is built from it."""
    write_json_atomic(run_dir / "summary.json", summary)
    write_scores_csv(run_dir, summary)


def _repeat_entry(summary: dict[str, Any], repeat: int) -> dict[str, Any]:
    for entry in summary["repeats"]:
        if entry["repeat"] == repeat:
            return entry
    entry = {"repeat": repeat, "metrics": {}}  # metrics before counts, latency and tokens
    summary["repeats"].append(entry)
    summary["repeats"].sort(key=lambda item: item["repeat"])
    return entry


def _repeat_stats(predictions: list[dict[str, Any]], n_selected: int) -> dict[str, Any]:
    counts = {status: 0 for status in STATUSES}
    for prediction in predictions:
        counts[prediction["status"]] = counts.get(prediction["status"], 0) + 1
    counts["missing"] = n_selected - len(predictions)
    tokens = [p["tokens"] for p in predictions if isinstance(p.get("tokens"), dict)]
    return {
        "latency_s": _stats([p["latency_s"] for p in predictions if p.get("latency_s") is not None]),
        "tokens": {
            "n_reported": len(tokens),
            "input": _stats([t.get("input", 0) for t in tokens]),
            "output": _stats([t.get("output", 0) for t in tokens]),
        },
        "counts": counts,
    }


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"total": sum(values), "avg": mean(values), "min": min(values), "max": max(values)}


def _averages(repeats: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({key for entry in repeats for key in entry.get("metrics", {})})
    averages = {}
    for key in keys:
        summaries = [entry["metrics"][key] for entry in repeats if key in entry.get("metrics", {})]
        averages[key] = {}
        for field in ("score_all", "score_answered"):
            values = [s[field] for s in summaries if s.get(field) is not None]
            averages[key][field] = mean(values) if values else None
        averages[key]["repeats"] = len(summaries)
    return averages


def _print_results(run_dir: Path, summary: dict[str, Any]) -> None:
    print(f"\nResults ({run_dir}):")
    for entry in summary["repeats"]:
        counts = ", ".join(f"{k} {v}" for k, v in entry.get("counts", {}).items() if v)
        print(f"  repeat {entry['repeat']}: {counts}")
        for key, metric in entry.get("metrics", {}).items():
            print(f"    {key:<28} {_fmt_scores(metric)}")
    if len(summary["repeats"]) > 1:
        print("  average:")
        for key, metric in summary["average"].items():
            print(f"    {key:<28} {_fmt_scores(metric)}  ({metric['repeats']} repeats)")


def _fmt_scores(metric: dict[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "  -   " if value is None else f"{value:.4f}"

    return f"score_all {fmt(metric.get('score_all'))}   score_answered {fmt(metric.get('score_answered'))}"


# --- helpers -------------------------------------------------------------------


def _selected_ids(project: Project, opts: RunOptions) -> list[int] | None:
    if opts.ids:
        return parse_ids(opts.ids)
    if opts.ids_file:
        return read_ids_file(opts.ids_file)
    if opts.subset:
        path = project.configs_dir / "subsets" / str(opts.benchmark) / f"{opts.subset}.txt"
        if not path.is_file():
            raise UserError(f"Subset '{opts.subset}' not found: {path}")
        return read_ids_file(path)
    return None


def _selected_questions(project: Project, spec: dict[str, Any]) -> list[dict[str, Any]]:
    by_id = {question["id"]: question for question in load_benchmark(project, spec["benchmark"])}
    missing = [qid for qid in spec["question_ids"] if qid not in by_id]
    if missing:
        raise UserError(f"The benchmark file no longer contains {len(missing)} of this run's questions")
    return [by_id[qid] for qid in spec["question_ids"]]


def _without_answer(question: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in question.items() if key != "answer"}


def _new_run_dir(project: Project, pipeline: str, benchmark: str, run_name: str | None) -> Path:
    parent = project.outputs_dir / pipeline / benchmark
    if run_name:
        if run_name in {".", ".."} or any(sep in run_name for sep in "/\\:"):
            raise UserError("--run-name must be a plain folder name")
        run_dir = parent / run_name
        if run_dir.exists():
            raise UserError(f"{run_dir} already exists; use --continue to continue it, or another --run-name")
    else:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir, suffix = parent / stamp, 2
        while run_dir.exists():
            run_dir, suffix = parent / f"{stamp}-{suffix}", suffix + 1
    (run_dir / "logs").mkdir(parents=True)
    return run_dir


def _check_unchanged(project: Project, run_dir: Path, summary: dict[str, Any], run_config: dict[str, Any]) -> None:
    """Refuse to continue a run whose pipeline settings, models or code changed since it started."""
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    changes = []
    if saved.get("pipeline") != redact(run_config["pipeline"]):
        changes.append(f"pipeline settings in configs/pipelines/{run_config['pipeline']['name']}.yaml")
    if saved.get("models") != redact(run_config["models"]):
        changes.append("model profiles used by the pipeline")
    current_source = pipeline_source(project, run_config["pipeline"]["name"])
    if current_source != summary.get("pipeline_source"):
        changes.append(f"pipeline code: {summary.get('pipeline_source')} -> {current_source}")
    if changes:
        raise UserError(
            "Can't continue this run, because these changed since it started:\n  - "
            + "\n  - ".join(changes)
            + "\nRevert them, or start a new run."
        )
    _warn_if_benchmark_changed(project, summary)


def _warn_if_benchmark_changed(project: Project, summary: dict[str, Any]) -> None:
    path = benchmark_path(project, summary["run"]["benchmark"])
    if path.is_file() and file_sha256(path) != summary.get("benchmark_sha256"):
        print(f"Warning: {path} changed since this run started.")
        log.warning("benchmark file changed since the run started: %s", path)


def _show_progress(repeat: int, done: int, total: int) -> None:
    line = f"Repeat {repeat}: {done}/{total} questions"
    if sys.stdout.isatty():
        print("\r" + line, end="", flush=True)
    elif done == total or total < 20 or done % max(1, total // 20) == 0:
        print(line, flush=True)


def _close_logging() -> None:
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()


def _setup_logging(run_dir: Path) -> None:
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    _close_logging()
    handler = logging.FileHandler(run_dir / "logs" / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def _command_line() -> str:
    return " ".join(["ise-vqa", *sys.argv[1:]]) if sys.argv else "ise-vqa"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
