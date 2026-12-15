from conftest import QUESTIONS

from evaluators.exact_match import ExactMatch
from evaluators.llm_judge import LLMJudge
from ise_vqa.scoring import score_predictions


def pred(qid, prediction, status="ok"):
    return {"id": qid, "status": status, "prediction": prediction}


def test_exact_match_scores_and_summary():
    evaluator = ExactMatch(key="exact_match", name="exact_match")
    predictions = [
        pred(0, 0),  # correct
        pred(1, 2),  # wrong
        pred(2, None, status="pipeline_error"),  # failure counts as 0
        pred(4, 1),  # no ground truth: skipped
        pred(5, "  dummy "),  # matches "Dummy." after normalization
        pred(6, "ELSE"),  # matches one of the accepted answers
    ]  # question 3 has no prediction: missing, counts as 0
    result = score_predictions(QUESTIONS, predictions, evaluator)
    summary = result["summary"]
    assert summary["n_scored"] == 6
    assert summary["n_no_ground_truth"] == 1
    assert summary["n_answered"] == 4
    assert summary["n_failed"] == 2
    assert summary["score_all"] == 3 / 6
    assert summary["score_answered"] == 3 / 4
    assert set(summary["by_type"]) == {"multiple_choice", "open_ended"}
    missing = next(row for row in result["per_question"] if row["id"] == 3)
    assert missing["status"] == "missing" and missing["score"] == 0.0


class FakeModel:
    profile_name = "fake"

    def __init__(self, replies):
        self.replies = replies
        self.prompts = []

    def complete(self, prompt, system_prompt=None):
        self.prompts.append(prompt)
        return self.replies.pop(0), {"input": 10, "output": 2}


def test_llm_judge_scores_and_records_bad_replies():
    model = FakeModel(['Sure. {"score": 4, "reason": "close"}', "no json here"])
    judge = LLMJudge(
        key="llm_judge@fake",
        name="llm_judge",
        params={"prompt": 'Q: {question} A: {answer} P: {prediction} -> {"score": n}', "max_score": 4, "workers": 1},
        model=model,
    )
    result = score_predictions(QUESTIONS, [pred(5, "a dog"), pred(6, "a cat")], judge)
    rows = {row["id"]: row for row in result["per_question"]}
    assert rows[5]["score"] == 1.0 and rows[5]["reason"] == "close"
    assert rows[6]["score"] is None and "no JSON" in rows[6]["scoring_error"]
    assert result["summary"]["n_scoring_errors"] == 1
    assert result["summary"]["score_all"] == 1.0
    assert result["summary"]["evaluator_tokens"] == {"input": 10, "output": 2}
    assert result["summary"]["n_not_applicable"] == 5  # multiple choice is not judged by default
    assert model.prompts[0] == 'Q: q5 A: Dummy. P: a dog -> {"score": n}'
    assert "A: something | else" in model.prompts[1]
