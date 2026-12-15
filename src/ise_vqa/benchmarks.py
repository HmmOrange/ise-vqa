"""Loading and validating normalized benchmarks (data/questions/normalized/<benchmark>.json)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .errors import UserError
from .project import Project

MULTIPLE_CHOICE = "multiple_choice"
OPEN_ENDED = "open_ended"
QUESTION_TYPES = (MULTIPLE_CHOICE, OPEN_ENDED)

_MAX_ERRORS_SHOWN = 20


def benchmark_path(project: Project, name: str) -> Path:
    return project.questions_dir / f"{name}.json"


def list_benchmarks(project: Project) -> list[str]:
    if not project.questions_dir.is_dir():
        return []
    return sorted(path.stem for path in project.questions_dir.glob("*.json"))


def load_benchmark(project: Project, name: str) -> list[dict[str, Any]]:
    path = benchmark_path(project, name)
    if not path.is_file():
        available = ", ".join(list_benchmarks(project)) or "none yet"
        raise UserError(
            f"Benchmark '{name}' not found at {path}.\n"
            f"Download and normalize it first with the scripts in scripts/. "
            f"Normalized benchmarks available: {available}"
        )
    return load_questions_file(path)


def load_questions_file(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    try:
        questions = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise UserError(f"{path} is not valid JSON: {exc}") from exc
    errors = validate_questions(questions)
    if errors:
        raise UserError(f"{path} does not match the normalized format:\n  " + "\n  ".join(errors))
    for question in questions:
        question.setdefault("meta", {})
    return questions


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_questions(questions: Any) -> list[str]:
    """Check a list of questions against the normalized format. Returns error messages."""
    if not isinstance(questions, list):
        return ["the file must contain a JSON array of questions"]
    errors: list[str] = []
    seen: set[int] = set()
    for index, question in enumerate(questions):
        for message in _validate_question(question, seen):
            errors.append(f"question at position {index}: {message}")
            if len(errors) >= _MAX_ERRORS_SHOWN:
                errors.append("… more errors not shown")
                return errors
    return errors


def _validate_question(question: Any, seen: set[int]) -> list[str]:
    if not isinstance(question, dict):
        return ["must be a JSON object"]
    errors = []
    qid = question.get("id")
    if not _is_int(qid) or qid < 0:
        errors.append(f"'id' must be a non-negative integer, got {qid!r}")
    elif qid in seen:
        errors.append(f"duplicate id {qid}")
    else:
        seen.add(qid)
    if question.get("original_id") is None:
        errors.append("'original_id' is missing")
    if not isinstance(question.get("video"), str) or not question["video"]:
        errors.append("'video' must be a path relative to data/videos/")
    if not isinstance(question.get("question"), str) or not question["question"].strip():
        errors.append("'question' must be non-empty text")
    if "meta" in question and not isinstance(question["meta"], dict):
        errors.append("'meta' must be an object")
    if "answer" not in question:
        errors.append("'answer' is missing (use null when the benchmark doesn't publish it)")

    qtype = question.get("type")
    answer = question.get("answer")
    if qtype == MULTIPLE_CHOICE:
        options = question.get("options")
        if not isinstance(options, list) or len(options) < 2 or not all(
            isinstance(option, str) for option in options
        ):
            errors.append("'options' must be a list of at least 2 strings")
        elif answer is not None and not (_is_int(answer) and 0 <= answer < len(options)):
            errors.append(f"'answer' must be an option index from 0 to {len(options) - 1}, got {answer!r}")
    elif qtype == OPEN_ENDED:
        if answer is not None and not _is_text_answer(answer):
            errors.append("'answer' must be text or a list of accepted texts")
    else:
        errors.append(f"'type' must be one of {', '.join(QUESTION_TYPES)}, got {qtype!r}")
    return errors


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text_answer(value: Any) -> bool:
    if isinstance(value, str):
        return True
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) for item in value)
