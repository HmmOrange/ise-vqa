import json
import shutil
from pathlib import Path

import pytest
import yaml

from ise_vqa import run as run_module
from ise_vqa.cli import main

REPO = Path(__file__).resolve().parents[1]

QUESTIONS = [
    {"id": 0, "original_id": "a", "video": "tiny/v0.mp4", "type": "multiple_choice",
     "question": "q0", "options": ["x", "y", "z"], "answer": 0, "meta": {}},
    {"id": 1, "original_id": "b", "video": "tiny/v1.mp4", "type": "multiple_choice",
     "question": "q1", "options": ["x", "y", "z"], "answer": 0, "meta": {}},
    {"id": 2, "original_id": "c", "video": "tiny/v2.mp4", "type": "multiple_choice",
     "question": "q2", "options": ["x", "y", "z"], "answer": 1, "meta": {}},
    {"id": 3, "original_id": "d", "video": "tiny/v3.mp4", "type": "multiple_choice",
     "question": "q3", "options": ["x", "y", "z"], "answer": 0, "meta": {}},
    {"id": 4, "original_id": "e", "video": "tiny/v4.mp4", "type": "multiple_choice",
     "question": "q4", "options": ["x", "y"], "answer": None, "meta": {}},
    {"id": 5, "original_id": "f", "video": "tiny/v5.mp4", "type": "open_ended",
     "question": "q5", "answer": "Dummy.", "meta": {}},
    {"id": 6, "original_id": "g", "video": "tiny/v6.mp4", "type": "open_ended",
     "question": "q6", "answer": ["something", "else"], "meta": {}},
]


def write_yaml(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(run_module, "POLL_INTERVAL_S", 0.05)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A throwaway project: real adapters and configs, a tiny benchmark."""
    root = tmp_path / "project"
    shutil.copytree(REPO / "adapters", root / "adapters", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "configs" / "pipelines", root / "configs" / "pipelines")
    shutil.copytree(REPO / "configs" / "evaluators", root / "configs" / "evaluators")
    write_yaml(root / "configs" / "benchmarks" / "tiny.yaml", {"evaluators": ["exact_match"]})
    write_yaml(
        root / "configs" / "pipelines" / "flaky.yaml",
        {
            "adapter": "dummy",
            "environment": "runner",
            "params": {
                "strategy": "first",
                "infra_error_once_ids": [1],
                "pipeline_error_ids": [2],
                "unparsed_ids": [3],
            },
        },
    )
    write_yaml(
        root / "configs" / "config.yaml",
        {"models": {"judge": {"provider": "openai_compatible", "model": "m", "api_key": "sk-secret-123"}}},
    )
    questions = root / "data" / "questions" / "normalized" / "tiny.json"
    questions.parent.mkdir(parents=True)
    questions.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    return root


@pytest.fixture
def cli(root: Path):
    def invoke(*args: str) -> int:
        return main(["--root", str(root), *args])

    return invoke


def only_run_dir(root: Path, pipeline: str, benchmark: str = "tiny") -> Path:
    runs = [p for p in (root / "outputs" / pipeline / benchmark).iterdir() if p.is_dir()]
    assert len(runs) == 1, runs
    return runs[0]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
