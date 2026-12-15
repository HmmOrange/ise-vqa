"""Exact match: the chosen option index, or the answer text after light normalization."""

from __future__ import annotations

import re
from typing import Any

from .base import Evaluator, register

_WHITESPACE = re.compile(r"\s+")
_EDGE_PUNCTUATION = " \t\n.,;:!?\"'`"


def normalize_text(text: str) -> str:
    """Case-fold, collapse whitespace, and strip punctuation at both ends."""
    return _WHITESPACE.sub(" ", str(text).casefold()).strip(_EDGE_PUNCTUATION)


@register("exact_match")
class ExactMatch(Evaluator):
    """Multiple choice: 1 if the predicted option index is the answer.

    Open-ended: 1 if the prediction equals the answer (or one of the accepted
    answers). params.normalize (default true) applies normalize_text first.
    """

    def score(self, question: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
        predicted = prediction["prediction"]
        answer = question["answer"]
        if question["type"] == "multiple_choice":
            return {"score": float(predicted == answer)}
        accepted = answer if isinstance(answer, list) else [answer]
        if self.params.get("normalize", True):
            predicted = normalize_text(predicted)
            accepted = [normalize_text(item) for item in accepted]
        return {"score": float(predicted in accepted)}
