import importlib.util
import random
from pathlib import Path

import pytest

from ise_vqa.benchmarks import validate_questions

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "normalize_traffic_mc.py"
spec = importlib.util.spec_from_file_location("normalize_traffic_mc", SCRIPT)
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def question(index, answer):
    return {"id": index, "original_id": f"Q{index}", "video": "traffic/v.mp4", "type": "open_ended",
            "question": "?", "answer": answer, "meta": {}}


def test_count_options_keep_the_wording_and_never_repeat_the_answer():
    for seed in range(30):
        rng = random.Random(seed)
        assert "7 ô tô" not in (options := mc.count_options("7 ô tô", rng)) and len(set(options)) == 4
        assert all(option.endswith(" ô tô") for option in options)
        assert not {"Ba xe.", "Không xe."} & set(mc.count_options("Ba xe.", rng))
        assert all(int(option) >= 0 for option in mc.count_options("1", rng))


def test_the_answer_is_the_index_of_the_published_text():
    questions = mc.to_multiple_choice(
        [question(0, ["Rẽ trái.", "trái"]), *(question(i, "3") for i in range(1, 10))], {"Q0": ["a", "b", "c", "d"]})
    assert validate_questions(questions) == []
    assert questions[0]["options"][questions[0]["answer"]] == "Rẽ trái."
    assert sorted(q["answer"] for q in questions) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_a_wrong_option_may_not_be_an_accepted_answer():
    with pytest.raises(ValueError, match="accepted answer"):
        mc.to_multiple_choice([question(0, ["Rẽ trái.", "trái"])], {"Q0": ["Trái", "b", "c", "d"]})
