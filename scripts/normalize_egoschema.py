"""Normalize EgoSchema into data/questions/normalized/egoschema.json.

    uv run python scripts/download_egoschema.py     # first
    uv run python scripts/normalize_egoschema.py

Reads data/questions/raw/egoschema/{questions.json, subset_answers.json} and writes:
- data/questions/normalized/egoschema.json: all 5031 questions, in the order of
  questions.json. The 500 with published answers have `answer` set and
  `meta.subset: true`; the rest have `answer: null` (they run but aren't scored).
- configs/subsets/egoschema/subset.txt: the IDs of those 500 questions, so
  `ise-vqa run ... --benchmark egoschema --subset subset` runs only the scorable part.

Question and option texts are kept exactly as published.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ise_vqa.benchmarks import validate_questions
from ise_vqa.cli import main as cli_main
from ise_vqa.jsonio import write_json_atomic
from ise_vqa.project import Project

BENCHMARK = "egoschema"
NUM_OPTIONS = 5


def normalize(raw_questions: list[dict[str, Any]], answers: dict[str, int]) -> list[dict[str, Any]]:
    """Convert EgoSchema's questions (and the public subset's answers) to the normalized format."""
    unknown = set(answers) - {q["q_uid"] for q in raw_questions}
    if unknown:
        raise ValueError(f"{len(unknown)} answers belong to no question, e.g. {sorted(unknown)[:3]}")
    normalized = []
    for index, raw in enumerate(raw_questions):
        uid = raw["q_uid"]
        answer = answers.get(uid)
        normalized.append({
            "id": index,
            "original_id": uid,
            "video": f"{BENCHMARK}/{uid}.mp4",
            "type": "multiple_choice",
            "question": raw["question"],
            "options": [raw[f"option {i}"] for i in range(NUM_OPTIONS)],
            "answer": answer,
            "meta": {"subset": answer is not None, "google_drive_id": raw.get("google_drive_id")},
        })
    return normalized


def subset_file_text(questions: list[dict[str, Any]], ref: str) -> str:
    ids = [q["id"] for q in questions if q["meta"]["subset"]]
    header = (
        "# EgoSchema's public subset: the questions whose answers are published (subset_answers.json).\n"
        f"# Written by scripts/normalize_egoschema.py from EgoSchema commit {ref}.\n"
    )
    return header + "".join(f"{qid}\n" for qid in ids)


def main() -> int:
    project = Project.load()
    raw_dir = project.data_dir / "questions" / "raw" / BENCHMARK
    paths = [raw_dir / "questions.json", raw_dir / "subset_answers.json"]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"error: missing {', '.join(missing)}\nRun scripts/download_egoschema.py first.", file=sys.stderr)
        return 2

    raw_questions = json.loads(paths[0].read_text(encoding="utf-8"))
    answers = json.loads(paths[1].read_text(encoding="utf-8"))
    questions = normalize(raw_questions, answers)
    errors = validate_questions(questions)
    if errors:
        print("error: normalized questions are invalid:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1

    out = project.questions_dir / f"{BENCHMARK}.json"
    write_json_atomic(out, questions)
    print(f"Wrote {len(questions)} questions to {out}")

    source = raw_dir / "source.json"
    ref = json.loads(source.read_text(encoding="utf-8")).get("ref", "unknown") if source.is_file() else "unknown"
    subset = project.configs_dir / "subsets" / BENCHMARK / "subset.txt"
    subset.parent.mkdir(parents=True, exist_ok=True)
    subset.write_text(subset_file_text(questions, ref), encoding="utf-8")
    print(f"Wrote the {sum(q['meta']['subset'] for q in questions)} answered IDs to {subset}")

    video_dir = project.videos_dir
    absent = [q for q in questions if not (video_dir / q["video"]).is_file()]
    absent_subset = sum(q["meta"]["subset"] for q in absent)
    if absent:
        print(f"note: {len(absent)} videos not downloaded yet ({absent_subset} of them in the subset)")

    return cli_main(["--root", str(project.root), "validate", BENCHMARK])


if __name__ == "__main__":
    sys.exit(main())
