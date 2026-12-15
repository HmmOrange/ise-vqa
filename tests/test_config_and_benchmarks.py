import copy

from conftest import QUESTIONS

from ise_vqa.benchmarks import validate_questions
from ise_vqa.config import expand_env, redact


def test_expand_env(monkeypatch):
    monkeypatch.setenv("ISE_TEST_KEY", "abc")
    monkeypatch.delenv("ISE_TEST_MISSING", raising=False)
    data = {
        "a": "${ISE_TEST_KEY}",
        "b": "${ISE_TEST_MISSING:-http://localhost:8000}",
        "c": "${ISE_TEST_MISSING}",
        "d": ["x-${ISE_TEST_KEY}-y", 3],
    }
    assert expand_env(data) == {"a": "abc", "b": "http://localhost:8000", "c": None, "d": ["x-abc-y", 3]}


def test_redact_hides_secrets_only():
    data = {"api_key": "sk-1", "nested": {"hf_token": "t", "max_tokens": 512, "password": None}, "model": "m"}
    assert redact(data) == {"api_key": "***", "nested": {"hf_token": "***", "max_tokens": 512, "password": None}, "model": "m"}


def test_valid_questions_pass():
    assert validate_questions(QUESTIONS) == []


def test_invalid_questions_are_reported():
    bad = copy.deepcopy(QUESTIONS[:3])
    bad[0]["answer"] = 3  # out of range
    bad[1]["id"] = 0  # duplicate
    del bad[2]["options"]
    errors = validate_questions(bad)
    assert any("option index" in e for e in errors)
    assert any("duplicate id" in e for e in errors)
    assert any("'options'" in e for e in errors)
    assert validate_questions({"not": "a list"})
