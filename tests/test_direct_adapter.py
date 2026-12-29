"""Pieces of the direct adapter that don't need a model."""

import importlib.util
import sys

import pytest

from conftest import REPO

sys.path.insert(0, str(REPO / "adapters"))
spec = importlib.util.spec_from_file_location("direct_adapter", REPO / "adapters" / "direct" / "adapter.py")
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)
import adapter_kit as kit  # noqa: E402


def test_option_parsing_reads_the_last_answer_line():
    assert direct.parse_option("Answer: 3", 5) == 3
    assert direct.parse_option("The men turn a crank.\n\nAnswer: **2**\n", 5) == 2
    assert direct.parse_option("**Answer:** 4. strum the string", 5) == 4
    assert direct.parse_option("Answer: 1\nwait\nAnswer: option 0", 5) == 0
    assert direct.parse_option("... so it is cleaning dishes. Answer: 3", 5) == 3
    assert direct.parse_option("Let me find the answer: maybe 1.\nAnswer: 4", 5) == 4
    assert direct.parse_option("Answer: 5", 5) is None  # no such option
    assert direct.parse_option("Answer: 12", 5) is None
    assert direct.parse_option("The correct option is 2.", 5) is None  # no Answer line
    assert direct.parse_option("3", 5) is None
    assert direct.parse_option("Answer: none of them", 5) is None
    assert direct.parse_option("", 5) is None and direct.parse_option(None, 5) is None


def test_open_answer_parsing():
    assert direct.parse_open("Xe buýt màu xanh.\nAnswer: Xanh lam") == "Xanh lam"
    assert direct.parse_open("**Answer:** **7 xe**") == "7 xe"
    assert direct.parse_open("Xanh lam") is None
    assert direct.parse_open("Answer:   ") is None and direct.parse_open(None) is None


def test_prompts():
    mc = direct.build_prompt({"type": "multiple_choice", "question": "Q?", "options": ["a", "b"]})
    assert "Question: Q?" in mc and "0. a\n1. b" in mc and mc.endswith('"Answer: <number of the correct option>".')
    oe = direct.build_prompt({"type": "open_ended", "question": "Màu gì?"})
    assert "Question: Màu gì?" in oe and "same language as the question" in oe


def test_rate_limits_and_server_errors_are_infra_errors():
    for code in (429, 502, "503", None):
        with pytest.raises(kit.InfraError):
            direct._raise_api_error(code, "x")
    for code in (400, 413):
        with pytest.raises(RuntimeError) as info:
            direct._raise_api_error(code, "x")
        assert not isinstance(info.value, kit.InfraError)
