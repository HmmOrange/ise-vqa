import sys

from conftest import REPO

sys.path.insert(0, str(REPO / "adapters"))
import adapter_kit as kit  # noqa: E402

MC = {"id": 0, "type": "multiple_choice", "options": ["a", "b", "c"]}
OE = {"id": 1, "type": "open_ended"}


class Fixed(kit.Adapter):
    def __init__(self, result):
        self.result = result

    def answer(self, question):
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def status(result, question=MC):
    return kit.run_question(Fixed(result), question)


def test_statuses():
    ok = status(kit.Answer("B", 1, tokens={"input": 5, "output": 1}))
    assert ok["status"] == "ok" and ok["prediction"] == 1 and ok["tokens"] == {"input": 5, "output": 1}
    assert status(kit.Answer("??", None))["status"] == "unparsed"
    assert status(kit.Answer("D", 3))["status"] == "unparsed"
    assert status(kit.Answer("yes", True))["status"] == "unparsed"
    assert status(kit.Answer("", ""), OE)["status"] == "unparsed"
    assert status(kit.Answer("a dog", "a dog"), OE)["status"] == "ok"


def test_errors_are_classified():
    assert status(ValueError("bug"))["status"] == "pipeline_error"
    assert status(kit.InfraError("down"))["status"] == "infra_error"
    assert status(ConnectionResetError())["status"] == "infra_error"

    class RateLimitError(Exception):
        pass

    assert status(RateLimitError())["status"] == "infra_error"
    failed = status(ValueError("bug"))
    assert "ValueError: bug" in failed["error"] and failed["prediction"] is None
    assert failed["raw_output"] is None
