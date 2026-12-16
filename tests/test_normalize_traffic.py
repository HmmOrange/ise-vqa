import importlib.util
import json
from pathlib import Path

from ise_vqa.benchmarks import validate_questions

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "normalize_traffic.py"
spec = importlib.util.spec_from_file_location("normalize_traffic", SCRIPT)
normalize_traffic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(normalize_traffic)


def raw(qid, type_, value, display, aliases=()):
    return {
        "question_id": qid, "video_path": f"videos/{qid}.mp4", "question": f"{qid}?",
        "answer": {"type": type_, "value": value, "display_value_vi": display},
        "answer_aliases": list(aliases), "question_subtype": "left_turn", "primary_capability": "G3",
        "camera_id": "CAM01", "duration_seconds": 10.0, "duration_bucket": "D1",
    }


def test_normalize():
    questions = normalize_traffic.normalize(
        [
            raw("Q001", "free_text", "Có", "Có"),
            raw("Q002", "categorical", "left", "Rẽ trái.", ["trái", "Rẽ trái."]),
            raw("Q003", "integer", 3, "Ba đợt."),
            raw("Q004", "integer", 3, "3"),
            raw("Q005", "unanswerable", None, "Không thể xác định."),
        ],
        {"mapping": {f"Q00{i}": "G2" for i in range(1, 6)}},
    )
    assert validate_questions(questions) == []
    assert [q["id"] for q in questions] == [0, 1, 2, 3, 4]
    assert questions[0]["original_id"] == "Q001"
    assert questions[0]["video"] == "traffic/Q001.mp4"
    assert [q["answer"] for q in questions] == [
        "Có", ["Rẽ trái.", "trái"], ["Ba đợt.", "3"], "3", "Không thể xác định.",
    ]
    assert questions[0]["meta"]["capability"] == "G2"  # capabilities.json wins


def test_what_adapters_see_does_not_hint_at_the_answer():
    question = normalize_traffic.normalize(
        [raw("Q001", "unanswerable", None, "Không thể xác định.")], {"mapping": {"Q001": "G2"}}
    )[0]
    visible = json.dumps({k: v for k, v in question.items() if k != "answer"}, ensure_ascii=False)
    assert "left_turn" not in visible and "unanswerable" not in visible
