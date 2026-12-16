"""Pieces of the LVNet adapter that don't need the pipeline."""

import importlib.util
import sys

from conftest import REPO

sys.path.insert(0, str(REPO / "adapters"))
spec = importlib.util.spec_from_file_location("lvnet_adapter", REPO / "adapters" / "lvnet" / "adapter.py")
lvnet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lvnet)


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


class FakeRequests:
    def __init__(self):
        self.calls = []

    def post(self, url, headers=None, json=None, **kwargs):
        self.calls.append((url, headers, json))
        return FakeResponse({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 7}})


def test_redirect_sends_openai_calls_to_the_profile():
    fake, usage = FakeRequests(), lvnet.Usage()
    redirect = lvnet.Redirect(fake, "http://qwen:3000/v1", "secret", {"chat_template_kwargs": {"enable_thinking": False}}, usage)
    body = {"model": "Qwen/x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2000}
    redirect.post("https://api.openai.com/v1/chat/completions",
                  headers={"Content-Type": "application/json", "Authorization": "Bearer ADD"}, json=body)
    redirect.post("https://api.openai.com/v1/chat/completions", headers={}, json=body)
    url, headers, sent = fake.calls[0]
    assert url == "http://qwen:3000/v1/chat/completions"
    assert headers == {"Content-Type": "application/json", "Authorization": "Bearer secret"}
    assert sent["messages"] == body["messages"] and sent["max_tokens"] == 2000  # upstream request kept
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert usage.tokens() == {"input": 200, "output": 14}
    fake.codes = "requests.codes"
    assert redirect.codes == "requests.codes"  # everything else passes through to requests


def test_cost_is_recorded_per_call_when_reported():
    costs = []
    usage = lvnet.Usage(costs.append)
    usage.add({"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.002})
    usage.add({"prompt_tokens": 1, "completion_tokens": 1})
    usage.reset()
    assert costs == [0.002]


def test_selection_parsing():
    assert lvnet._parse_selection('{"selection": 3, "reasons": "cleaning dishes"}') == 3
    assert lvnet._parse_selection('```json\n{"selection": "2", "reasons": "x"}\n```') == 2
    assert lvnet._parse_selection("I think option 3") is None
    assert lvnet._parse_selection(None) is None


def test_open_ended_answer_parsing():
    assert lvnet._parse_answer('{"answer": "Xanh lam", "reasons": "x"}') == "Xanh lam"
    assert lvnet._parse_answer('```json\n{"answer": "a \\"b\\"", "reasons": unquoted}\n```') == 'a "b"'
    assert lvnet._parse_answer('{"answer": 7, "reasons": "x"}') == "7"
    assert lvnet._parse_answer("Xanh lam") is None and lvnet._parse_answer(None) is None
