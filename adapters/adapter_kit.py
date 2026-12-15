"""Helpers for writing an adapter. Standard library only.

Adapters run inside their pipeline's own environment, which doesn't have ise-vqa
installed. The runner puts adapters/ on PYTHONPATH, so `import adapter_kit` works.
Keep this module compatible with Python 3.8.

An adapter subclasses Adapter and calls main():

    import adapter_kit as kit

    class MyAdapter(kit.Adapter):
        def setup(self, job):            # once per process: load models, etc.
            ...
        def answer(self, question):       # once per question
            return kit.Answer(raw_output=text, prediction=2, tokens={"input": 10, "output": 3})

    if __name__ == "__main__":
        kit.main(MyAdapter())

The runner sends the job as JSON on stdin. main() runs every question, records
time, status and errors, and rewrites the predictions file after each question.

Remember the adapter rule in CLAUDE.md: connect the pipeline, never fix or tune it.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

PROTOCOL_VERSION = 1

OK = "ok"
UNPARSED = "unparsed"
PIPELINE_ERROR = "pipeline_error"
INFRA_ERROR = "infra_error"

# Exceptions treated as infrastructure failures (rerun by --continue), matched by
# class name anywhere in the exception's class hierarchy.
INFRA_EXCEPTION_NAMES = {
    "ConnectionError",
    "APIConnectionError",  # openai, also covers APITimeoutError
    "RateLimitError",
    "InternalServerError",
    "ServiceUnavailableError",
    "OutOfMemoryError",  # torch.cuda.OutOfMemoryError
}


class InfraError(Exception):
    """Raise for failures outside the pipeline (server down, rate limit, ...).

    The question gets status "infra_error" and `ise-vqa run --continue` reruns it.
    """


class Answer:
    """What the pipeline answered for one question.

    prediction: the option index (int) for multiple choice, text for open-ended,
                or None if the pipeline's output couldn't be mapped to an answer.
    raw_output: the pipeline's output as it was, before any parsing.
    tokens:     {"input": n, "output": n} if the pipeline reports token usage.
    meta:       anything else worth keeping for this question.
    """

    def __init__(
        self,
        raw_output: Any,
        prediction: Any = None,
        tokens: Optional[Dict[str, int]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.raw_output = raw_output
        self.prediction = prediction
        self.tokens = tokens
        self.meta = meta or {}


class Job:
    """The work the runner gave this adapter process."""

    def __init__(self, payload: Dict[str, Any]):
        version = payload.get("protocol")
        if version != PROTOCOL_VERSION:
            raise RuntimeError(
                "Job protocol %r does not match adapter_kit protocol %r" % (version, PROTOCOL_VERSION)
            )
        self.payload = payload
        self.params = payload.get("params") or {}  # type: Dict[str, Any]
        self.models = payload.get("models") or {}  # type: Dict[str, Dict[str, Any]]
        self.output_path = Path(payload["output_path"])
        self.artifacts_dir = Path(payload["artifacts_dir"])
        self.videos_root = Path(payload["videos_root"])
        self.pipeline_root = Path(payload["pipeline_root"])
        self.repeat = int(payload.get("repeat", 1))
        self.worker = int(payload.get("worker", 0))
        wanted = list(payload["question_ids"])
        with open(payload["input_path"], encoding="utf-8") as handle:
            by_id = {q["id"]: q for q in json.load(handle)}
        self.questions = [by_id[qid] for qid in wanted]  # type: List[Dict[str, Any]]
        self._cost_lock = threading.Lock()

    @classmethod
    def from_stdin(cls) -> "Job":
        return cls(json.loads(sys.stdin.read()))

    def video_path(self, question: Dict[str, Any]) -> Path:
        """Absolute path of the question's video. Read it; never write next to it."""
        return self.videos_root / question["video"]

    def record_cost(self, usd: float) -> None:
        """Log the cost of one model call, as reported by the provider. Safe to call from threads.

        Call it for every response, also ones the pipeline then fails on: they are paid
        for too. The runner adds the costs up in resources.csv.
        """
        line = json.dumps({"time": time.time(), "cost_usd": float(usd)}) + "\n"
        with self._cost_lock:
            with open(self.artifacts_dir / ("model_costs_w%d.jsonl" % self.worker), "a", encoding="utf-8") as handle:
                handle.write(line)

    def model(self, role: str) -> Dict[str, Any]:
        """The model profile (from config.yaml) the pipeline config assigned to `role`."""
        if role not in self.models:
            raise KeyError("No model for role %r; the pipeline config defines %s" % (role, sorted(self.models)))
        return self.models[role]


class Adapter:
    def setup(self, job: Job) -> None:
        """Called once before the first question."""

    def answer(self, question: Dict[str, Any]) -> Answer:
        """Answer one question. `question` has no ground-truth answer."""
        raise NotImplementedError

    def teardown(self) -> None:
        """Called once after the last question, also after an error."""


def is_infra_error(exc: BaseException) -> bool:
    if isinstance(exc, InfraError):
        return True
    return any(cls.__name__ in INFRA_EXCEPTION_NAMES for cls in type(exc).__mro__)


def check_prediction(question: Dict[str, Any], prediction: Any) -> Optional[str]:
    """None if the prediction fits the question type, else why it doesn't."""
    if prediction is None:
        return "the pipeline's output could not be mapped to an answer"
    if question["type"] == "multiple_choice":
        options = question.get("options") or []
        if not isinstance(prediction, int) or isinstance(prediction, bool) or not 0 <= prediction < len(options):
            return "prediction %r is not an option index from 0 to %d" % (prediction, len(options) - 1)
    elif not isinstance(prediction, str) or not prediction.strip():
        return "prediction %r is not non-empty text" % (prediction,)
    return None


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    for attempt in range(50):  # Windows: the runner may be reading the file
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)


def run_question(adapter: Adapter, question: Dict[str, Any]) -> Dict[str, Any]:
    # Field order is the order in the predictions file: the answer first, errors last.
    record = {
        "id": question["id"],
        "prediction": None,
        "status": OK,
        "raw_output": None,
        "latency_s": None,
        "tokens": None,
        "meta": {},
        "error": None,
    }  # type: Dict[str, Any]
    start = time.perf_counter()
    try:
        answer = adapter.answer(question)
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001 - record the failure and move on
        record["status"] = INFRA_ERROR if is_infra_error(exc) else PIPELINE_ERROR
        record["error"] = traceback.format_exc()
        traceback.print_exc()
    else:
        record["raw_output"] = answer.raw_output
        record["tokens"] = answer.tokens
        record["meta"] = answer.meta
        problem = check_prediction(question, answer.prediction)
        if problem:
            record["status"] = UNPARSED
            record["error"] = problem
        else:
            record["prediction"] = answer.prediction
    record["latency_s"] = round(time.perf_counter() - start, 3)
    return record


def main(adapter: Adapter) -> None:
    job = Job.from_stdin()
    job.artifacts_dir.mkdir(parents=True, exist_ok=True)
    records = []  # type: List[Dict[str, Any]]
    write_json_atomic(job.output_path, records)
    total = len(job.questions)
    print("adapter: worker %d, repeat %d, %d question(s)" % (job.worker, job.repeat, total), flush=True)
    try:
        adapter.setup(job)
        for index, question in enumerate(job.questions, 1):
            record = run_question(adapter, question)
            records.append(record)
            write_json_atomic(job.output_path, records)
            print(
                "[%d/%d] id=%s status=%s %.1fs" % (index, total, record["id"], record["status"], record["latency_s"]),
                flush=True,
            )
    finally:
        adapter.teardown()
