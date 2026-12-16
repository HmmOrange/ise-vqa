"""Normalize NExT-QA's validation split into data/questions/normalized/nextqa.json.

    python scripts/download_nextqa.py     # first
    python scripts/normalize_nextqa.py

Reads data/questions/raw/nextqa/{val_mc.csv, val_oe.csv} and writes:
- data/questions/normalized/nextqa.json: the multiple-choice questions, then the
  open-ended ones, each in the order of its file.
- configs/subsets/nextqa/{val_mc_first100, val_oe_first100}.txt: the IDs of the
  first 100 questions of each, for `ise-vqa run ... --benchmark nextqa --subset <name>`.

Question, option and answer texts are kept exactly as published.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

from ise_vqa.benchmarks import validate_questions
from ise_vqa.cli import main as cli_main
from ise_vqa.jsonio import write_json_atomic
from ise_vqa.project import Project

BENCHMARK = "nextqa"
NUM_OPTIONS = 5
FIRST = 100


def normalize(mc_rows: list[dict[str, str]], oe_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Convert the rows of val_mc.csv and val_oe.csv to the normalized format."""
    questions: list[dict[str, Any]] = []
    for version, rows in (("mc", mc_rows), ("oe", oe_rows)):
        for row in rows:
            question: dict[str, Any] = {
                "id": len(questions),
                # qid only counts within a video, and both versions use the same numbers
                "original_id": f"{version}_{row['video']}_{row['qid']}",
                "video": f"{BENCHMARK}/{row['video']}.mp4",
                "type": "multiple_choice" if version == "mc" else "open_ended",
                "question": row["question"],
            }
            if version == "mc":
                question["options"] = [row[f"a{i}"] for i in range(NUM_OPTIONS)]
                question["answer"] = int(row["answer"])
            else:
                question["answer"] = row["answer"]
            question["meta"] = {"split": "val", "category": row["type"]}
            questions.append(question)
    return questions


def first_ids(questions: list[dict[str, Any]], qtype: str, n: int = FIRST) -> list[int]:
    return [q["id"] for q in questions if q["type"] == qtype][:n]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    project = Project.load()
    raw_dir = project.data_dir / "questions" / "raw" / BENCHMARK
    paths = [raw_dir / "val_mc.csv", raw_dir / "val_oe.csv"]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"error: missing {', '.join(missing)}\nRun scripts/download_nextqa.py first.", file=sys.stderr)
        return 2

    questions = normalize(read_rows(paths[0]), read_rows(paths[1]))
    errors = validate_questions(questions)
    if errors:
        print("error: normalized questions are invalid:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    out = project.questions_dir / f"{BENCHMARK}.json"
    write_json_atomic(out, questions)
    print(f"Wrote {len(questions)} questions to {out}")

    subset_dir = project.configs_dir / "subsets" / BENCHMARK
    subset_dir.mkdir(parents=True, exist_ok=True)
    for version, qtype in (("mc", "multiple_choice"), ("oe", "open_ended")):
        ids = first_ids(questions, qtype)
        path = subset_dir / f"val_{version}_first{FIRST}.txt"
        path.write_text(f"# The first {FIRST} questions of NExT-QA's val_{version}.csv, in file order (not a random sample).\n"
                        "# Written by scripts/normalize_nextqa.py.\n" + "".join(f"{i}\n" for i in ids), encoding="utf-8")
        absent = sum(not (project.videos_dir / questions[i]["video"]).is_file() for i in ids)
        print(f"Wrote {len(ids)} IDs to {path} ({absent} without their video)")
    return cli_main(["--root", str(project.root), "validate", BENCHMARK])


if __name__ == "__main__":
    sys.exit(main())
