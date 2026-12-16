import importlib.util
from pathlib import Path

from ise_vqa.benchmarks import validate_questions

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "normalize_nextqa.py"
spec = importlib.util.spec_from_file_location("normalize_nextqa", SCRIPT)
normalize_nextqa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(normalize_nextqa)


def test_both_versions_go_in_one_list():
    base = {"video": "42", "qid": "6", "type": "CH", "question": "how"}
    mc = {**base, "answer": "3", **{f"a{i}": f"option {i}" for i in range(5)}}
    questions = normalize_nextqa.normalize([mc, {**mc, "qid": "7"}], [{**base, "answer": "by hand"}])
    assert validate_questions(questions) == []
    assert [q["id"] for q in questions] == [0, 1, 2]
    assert [q["original_id"] for q in questions] == ["mc_42_6", "mc_42_7", "oe_42_6"]
    assert questions[0]["options"] == [f"option {i}" for i in range(5)]
    assert [q["answer"] for q in questions] == [3, 3, "by hand"]
    assert "options" not in questions[2]
    assert questions[2]["video"] == "nextqa/42.mp4"
    assert questions[2]["meta"] == {"split": "val", "category": "CH"}
    assert normalize_nextqa.first_ids(questions, "multiple_choice", 1) == [0]
    assert normalize_nextqa.first_ids(questions, "open_ended") == [2]
