import importlib.util
from pathlib import Path

import pytest

from ise_vqa.benchmarks import validate_questions

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "normalize_egoschema.py"
spec = importlib.util.spec_from_file_location("normalize_egoschema", SCRIPT)
normalize_egoschema = importlib.util.module_from_spec(spec)
spec.loader.exec_module(normalize_egoschema)


def raw(uid):
    return {"q_uid": uid, "google_drive_id": f"gd-{uid}", "question": f"What about {uid}?",
            **{f"option {i}": f"{uid} option {i}" for i in range(5)}}


def test_normalize_keeps_order_and_marks_the_public_subset():
    questions = normalize_egoschema.normalize([raw("a"), raw("b"), raw("c")], {"b": 3})
    assert validate_questions(questions) == []
    assert [q["original_id"] for q in questions] == ["a", "b", "c"]
    assert [q["id"] for q in questions] == [0, 1, 2]
    assert [q["answer"] for q in questions] == [None, 3, None]
    assert [q["meta"]["subset"] for q in questions] == [False, True, False]
    assert questions[1]["video"] == "egoschema/b.mp4"
    assert questions[1]["options"] == [f"b option {i}" for i in range(5)]
    text = normalize_egoschema.subset_file_text(questions, "abc123")
    assert [line for line in text.splitlines() if not line.startswith("#")] == ["1"]


def test_answers_for_unknown_questions_are_an_error():
    with pytest.raises(ValueError):
        normalize_egoschema.normalize([raw("a")], {"zzz": 0})
