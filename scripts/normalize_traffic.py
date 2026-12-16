"""Normalize the traffic benchmark into data/questions/normalized/traffic.json.

    uv run python scripts/download_traffic.py     # first
    uv run python scripts/normalize_traffic.py

Reads data/questions/raw/traffic/{benchmark.json, capabilities.json} and writes all 80
questions, in their original order, as open-ended questions. Texts are kept as published.

`answer` is the Vietnamese answer, or a list when the benchmark accepts more than one
text: the displayed answer, its published aliases, and the plain number for counts.
The two questions that can't be answered from the video have the benchmark's own
"cannot be determined" sentence as their answer.

Adapters can see `meta`, so it holds nothing that hints at the answer. In particular
`question_subtype` (e.g. "left_turn") and the answer's type ("unanswerable") are left out.
"""

from __future__ import annotations

import json
import sys
from pathlib import PurePosixPath
from typing import Any

from ise_vqa.benchmarks import validate_questions
from ise_vqa.cli import main as cli_main
from ise_vqa.jsonio import write_json_atomic
from ise_vqa.project import Project

BENCHMARK = "traffic"


def accepted_answers(raw: dict[str, Any]) -> str | list[str]:
    answer = raw["answer"]
    texts = [answer["display_value_vi"], *(raw.get("answer_aliases") or [])]
    if answer["type"] == "integer":
        texts.append(str(answer["value"]))
    texts = list(dict.fromkeys(texts))
    return texts[0] if len(texts) == 1 else texts


def normalize(raw_questions: list[dict[str, Any]], capabilities: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert the benchmark's questions to the normalized format.

    Capabilities come from capabilities.json, the benchmark's final mapping:
    `primary_capability` in benchmark.json is outdated or missing for some questions.
    """
    return [
        {
            "id": index,
            "original_id": raw["question_id"],
            "video": f"{BENCHMARK}/{PurePosixPath(raw['video_path']).name}",
            "type": "open_ended",
            "question": raw["question"],
            "answer": accepted_answers(raw),
            "meta": {
                "capability": capabilities["mapping"][raw["question_id"]],
                "camera_id": raw["camera_id"],
                "duration_seconds": raw["duration_seconds"],
                "duration_bucket": raw["duration_bucket"],
            },
        }
        for index, raw in enumerate(raw_questions)
    ]


def main() -> int:
    project = Project.load()
    raw_dir = project.data_dir / "questions" / "raw" / BENCHMARK
    paths = [raw_dir / "benchmark.json", raw_dir / "capabilities.json"]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"error: missing {', '.join(missing)}\nRun scripts/download_traffic.py first.", file=sys.stderr)
        return 2

    questions = normalize(*(json.loads(p.read_text(encoding="utf-8")) for p in paths))
    errors = validate_questions(questions)
    if errors:
        print("error: normalized questions are invalid:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1

    out = project.questions_dir / f"{BENCHMARK}.json"
    write_json_atomic(out, questions)
    print(f"Wrote {len(questions)} questions to {out}")

    absent = sum(not (project.videos_dir / q["video"]).is_file() for q in questions)
    if absent:
        print(f"note: {absent} videos not downloaded yet")

    return cli_main(["--root", str(project.root), "validate", BENCHMARK])


if __name__ == "__main__":
    sys.exit(main())
