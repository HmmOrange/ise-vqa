import pytest

from ise_vqa.errors import UserError
from ise_vqa.ids import parse_ids, read_ids_file, select_questions


@pytest.mark.parametrize(
    "text, expected",
    [
        ("42", [42]),
        ("10-13", [10, 11, 12, 13]),
        ("3,7,19", [3, 7, 19]),
        ("1-3, 9, 5-5", [1, 2, 3, 5, 9]),
        ("2,2,1-2", [1, 2]),
    ],
)
def test_parse_ids(text, expected):
    assert parse_ids(text) == expected


@pytest.mark.parametrize("text", ["", "a", "5-3", "1-", "-1", "1.5", ","])
def test_parse_ids_rejects(text):
    with pytest.raises(UserError):
        parse_ids(text)


def test_read_ids_file(tmp_path):
    path = tmp_path / "subset.txt"
    path.write_text("# my subset\n0-2\n7  # a comment\n\n9,11\n", encoding="utf-8")
    assert read_ids_file(path) == [0, 1, 2, 7, 9, 11]


def test_select_keeps_benchmark_order_and_limit():
    questions = [{"id": i} for i in range(10)]
    assert [q["id"] for q in select_questions(questions, [7, 2, 5])] == [2, 5, 7]
    assert [q["id"] for q in select_questions(questions, [7, 2, 5], limit=2)] == [2, 5]
    assert [q["id"] for q in select_questions(questions, None, limit=3)] == [0, 1, 2]


def test_select_unknown_ids():
    with pytest.raises(UserError, match="not in the benchmark"):
        select_questions([{"id": 0}, {"id": 1}], [1, 5])
