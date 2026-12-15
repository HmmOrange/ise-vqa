"""LLM judge: a chat model compares the prediction with the ground-truth answer.

The prompt and the score scale come from the evaluator's config
(configs/evaluators/<name>.yaml), and the model from a profile in config.yaml.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .base import EvaluationError, Evaluator, register

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


@register("llm_judge")
class LLMJudge(Evaluator):
    """params:
      prompt: template with {question}, {options}, {answer} and {prediction}.
              The judge must reply with a JSON object containing "score".
      system_prompt: optional.
      max_score: the judge's top score (default 1). Scores are divided by it.
      workers: questions judged at once (default 4).
    """

    uses_model = True
    default_question_types = ("open_ended",)
    default_workers = 4

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        if not self.params.get("prompt"):
            raise ValueError(f"Evaluator '{self.name}' needs params.prompt")
        self.max_score = float(self.params.get("max_score", 1))

    def score(self, question: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
        prompt = self._fill(self.params["prompt"], question, prediction)
        reply, tokens = self.model.complete(prompt, system_prompt=self.params.get("system_prompt"))
        raw_score, reason = self._parse(reply)
        if not 0 <= raw_score <= self.max_score:
            raise EvaluationError(f"judge score {raw_score} is outside 0..{self.max_score}: {reply!r}")
        return {
            "score": raw_score / self.max_score,
            "judge_score": raw_score,
            "reason": reason,
            "judge_output": reply,
            "tokens": tokens,
        }

    @staticmethod
    def _fill(template: str, question: dict[str, Any], prediction: dict[str, Any]) -> str:
        options = question.get("options") or []
        answer = question["answer"]
        predicted = prediction["prediction"]
        if question["type"] == "multiple_choice":
            answer = f"{answer}. {options[answer]}"
            predicted = f"{predicted}. {options[predicted]}"
        elif isinstance(answer, list):
            answer = " | ".join(answer)
        values = {
            "question": question["question"],
            "options": "\n".join(f"{index}. {option}" for index, option in enumerate(options)),
            "answer": str(answer),
            "prediction": str(predicted),
        }
        # Plain replacement, so JSON braces in the template need no escaping.
        for name, value in values.items():
            template = template.replace("{" + name + "}", value)
        return template

    @staticmethod
    def _parse(reply: str) -> tuple[float, Any]:
        match = _JSON_OBJECT.search(reply or "")
        if not match:
            raise EvaluationError(f"judge reply has no JSON object: {reply!r}")
        try:
            payload = json.loads(match.group(0))
            return float(payload["score"]), payload.get("reason")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise EvaluationError(f"could not read the judge's score ({exc}): {reply!r}") from exc
