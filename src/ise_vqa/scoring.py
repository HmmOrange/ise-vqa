"""Running evaluators over a repeat's predictions and summarizing the scores."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from typing import Any

import evaluators as evaluator_registry

from .errors import UserError
from .models import ChatModel
from .project import Project
from .resolve import resolve_model

log = logging.getLogger("ise_vqa")


def build_evaluators(project: Project, specs: list[dict[str, Any]]) -> list[evaluator_registry.Evaluator]:
    built = []
    for spec in specs:
        cls = evaluator_registry.get_evaluator_class(spec["type"])
        model = None
        if spec["model"]:
            profile = resolve_model(project, spec["model"], f"evaluator '{spec['name']}'")
            model = ChatModel(spec["model"], profile)
        try:
            built.append(
                cls(
                    key=spec["key"],
                    name=spec["name"],
                    question_types=spec["question_types"],
                    params=spec["params"],
                    model=model,
                )
            )
        except (TypeError, ValueError) as exc:
            raise UserError(f"Evaluator '{spec['name']}': {exc}") from exc
    return built


def score_predictions(
    questions: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    evaluator: evaluator_registry.Evaluator,
) -> dict[str, Any]:
    """Score the selected questions with one evaluator.

    Questions without a prediction "ok" score 0 (they count as failures).
    """
    by_id = {prediction["id"]: prediction for prediction in predictions}
    not_applicable = no_ground_truth = 0
    rows: list[dict[str, Any] | None] = []
    to_score: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for question in questions:
        if not evaluator.applies_to(question):
            not_applicable += 1
            continue
        if question.get("answer") is None:
            no_ground_truth += 1
            continue
        prediction = by_id.get(question["id"])
        status = prediction["status"] if prediction else "missing"
        if status != "ok":
            rows.append({"id": question["id"], "score": 0.0, "type": question["type"], "status": status})
        else:
            to_score.append((len(rows), question, prediction))
            rows.append(None)

    def run_one(item: tuple[int, dict[str, Any], dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        index, question, prediction = item
        # Score first, details after, errors last.
        row: dict[str, Any] = {"id": question["id"], "score": None, "type": question["type"], "status": "ok"}
        try:
            row.update(evaluator.score(question, prediction))
        except Exception as exc:  # noqa: BLE001 - one bad question must not stop scoring
            row["scoring_error"] = f"{type(exc).__name__}: {exc}"
        return index, row

    if evaluator.workers > 1 and len(to_score) > 1:
        with ThreadPoolExecutor(max_workers=evaluator.workers) as pool:
            results = list(pool.map(run_one, to_score))
    else:
        results = [run_one(item) for item in to_score]
    for index, row in results:
        rows[index] = row

    scored_rows: list[dict[str, Any]] = [row for row in rows if row is not None]
    overall = _summarize(scored_rows)
    # Scores first, then scores per question type, then counts.
    summary: dict[str, Any] = {key: overall.pop(key) for key in ("score_all", "score_answered")}
    types = sorted({row["type"] for row in scored_rows})
    if len(types) > 1:
        summary["by_type"] = {qtype: _summarize([r for r in scored_rows if r["type"] == qtype]) for qtype in types}
    summary.update(overall)
    summary["n_not_applicable"] = not_applicable
    summary["n_no_ground_truth"] = no_ground_truth
    if summary["n_scoring_errors"]:
        log.warning(
            "%s: %d question(s) could not be scored; they are left out of the averages",
            evaluator.key,
            summary["n_scoring_errors"],
        )
    return {
        "summary": summary,
        "evaluator": evaluator.name,
        "type": evaluator.type_name,
        "model": getattr(evaluator.model, "profile_name", None),
        "per_question": scored_rows,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if row.get("score") is not None]
    answered = [row for row in scored if row["status"] == "ok"]
    summary: dict[str, Any] = {
        # Failed questions count as 0.
        "score_all": mean(row["score"] for row in scored) if scored else None,
        # Only questions the pipeline answered.
        "score_answered": mean(row["score"] for row in answered) if answered else None,
        "n_scored": len(rows),
        "n_answered": len(answered),
        "n_failed": sum(1 for row in rows if row["status"] != "ok"),
        "n_scoring_errors": len(rows) - len(scored),
    }
    tokens = [row["tokens"] for row in rows if isinstance(row.get("tokens"), dict)]
    if tokens:
        summary["evaluator_tokens"] = {
            "input": sum(t.get("input", 0) for t in tokens),
            "output": sum(t.get("output", 0) for t in tokens),
        }
    return summary
