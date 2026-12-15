"""Base class and registry for evaluators."""

from __future__ import annotations

from typing import Any, Callable

_REGISTRY: dict[str, type["Evaluator"]] = {}


class EvaluationError(Exception):
    """Scoring one question failed (e.g. the judge's reply could not be read).

    The question is left out of the averages and counted as a scoring error.
    """


class Evaluator:
    """Scores one question at a time.

    Subclasses set `uses_model` if they need a chat model (passed in as `model`),
    and implement `score`. Only questions whose type is in `question_types`, that
    have a ground-truth answer, and whose prediction has status "ok" reach `score`.
    """

    type_name: str = ""
    uses_model: bool = False
    default_question_types: tuple[str, ...] = ("multiple_choice", "open_ended")
    # Number of questions scored at once. Raise it for evaluators that call an API.
    default_workers: int = 1

    def __init__(
        self,
        *,
        key: str,
        name: str,
        question_types: list[str] | None = None,
        params: dict[str, Any] | None = None,
        model: Any = None,
    ):
        self.key = key
        self.name = name
        self.question_types = tuple(question_types or self.default_question_types)
        self.params = dict(params or {})
        self.model = model
        self.workers = int(self.params.get("workers", self.default_workers))

    def applies_to(self, question: dict[str, Any]) -> bool:
        return question["type"] in self.question_types

    def score(self, question: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
        """Return {"score": float from 0 to 1, ...any details to keep}.

        May include "tokens": {"input": n, "output": n} for model usage.
        Raise EvaluationError if this question can't be scored.
        """
        raise NotImplementedError


def register(type_name: str) -> Callable[[type[Evaluator]], type[Evaluator]]:
    def decorator(cls: type[Evaluator]) -> type[Evaluator]:
        if type_name in _REGISTRY:
            raise ValueError(f"Evaluator type '{type_name}' is registered twice")
        cls.type_name = type_name
        _REGISTRY[type_name] = cls
        return cls

    return decorator


def get_evaluator_class(type_name: str) -> type[Evaluator]:
    return _REGISTRY[type_name]


def available_types() -> list[str]:
    return sorted(_REGISTRY)
