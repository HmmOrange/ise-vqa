"""Make traffic_mc: the traffic benchmark as multiple choice, 5 options per question.

    uv run python scripts/download_traffic.py        # first
    uv run python scripts/normalize_traffic_mc.py    # -> data/questions/normalized/traffic_mc.json

Same 80 questions, ids and videos as `traffic`. The correct option is the benchmark's displayed
answer, word for word. THE OTHER FOUR OPTIONS ARE NOT PART OF THE BENCHMARK:
- count questions: the neighbouring numbers, in the answer's own wording ("7 ô tô" -> "6 ô tô").
  Where the correct number falls among the five is random, so it isn't always the middle one.
- all others: written by Claude and checked against the benchmark's explanations, but not against
  the videos (traffic_mc_distractors.json).

Each position holds the correct option 16 times. Everything is fixed by SEED.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_traffic import BENCHMARK as SOURCE  # noqa: E402
from normalize_traffic import normalize  # noqa: E402

from ise_vqa.benchmarks import validate_questions  # noqa: E402
from ise_vqa.cli import main as cli_main  # noqa: E402
from ise_vqa.jsonio import write_json_atomic  # noqa: E402
from ise_vqa.project import Project  # noqa: E402

BENCHMARK = "traffic_mc"
NUM_OPTIONS = 5
SEED = 0
WORDS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười", "mười một"]
DISTRACTORS = Path(__file__).resolve().parent / "traffic_mc_distractors.json"


def count_options(answer: str, rng: random.Random) -> list[str]:
    """Four other counts in the wording of the answer, which starts with a number or a number word."""
    first, rest = re.fullmatch(r"(\S+)(.*)", answer, re.DOTALL).groups()
    in_words = not first.isdigit()
    value = WORDS.index(first.lower()) if in_words else int(first)
    step = 2 if value >= 10 else 1
    below = rng.randint(0, min(NUM_OPTIONS - 1, (value - in_words) // step))  # never "Không xe."
    values = [value + step * (k - below) for k in range(NUM_OPTIONS)]
    return [(WORDS[v].capitalize() if in_words else str(v)) + rest for v in values if v != value]


def to_multiple_choice(questions: list[dict[str, Any]], written: dict[str, list[str]]) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    positions = [index % NUM_OPTIONS for index in range(len(questions))]
    rng.shuffle(positions)
    converted = []
    for question, position in zip(questions, positions):
        accepted = question["answer"] if isinstance(question["answer"], list) else [question["answer"]]
        others = written.get(question["original_id"]) or count_options(accepted[0], rng)
        others = rng.sample(others, len(others))
        options = [*others[:position], accepted[0], *others[position:]]
        plain = [option.casefold().strip(" .") for option in options]
        if len(options) != NUM_OPTIONS or len(set(plain)) != NUM_OPTIONS:
            raise ValueError(f"{question['original_id']}: needs {NUM_OPTIONS} different options, got {options}")
        if {a.casefold().strip(" .") for a in accepted} & (set(plain) - {plain[position]}):
            raise ValueError(f"{question['original_id']}: a wrong option is an accepted answer: {options}")
        converted.append({
            **{key: question[key] for key in ("id", "original_id", "video")},
            "type": "multiple_choice", "question": question["question"], "options": options,
            "answer": position, "meta": question["meta"],
        })
    return converted


def main() -> int:
    project = Project.load()
    raw_dir = project.data_dir / "questions" / "raw" / SOURCE
    raw, capabilities = (json.loads((raw_dir / f"{name}.json").read_text(encoding="utf-8"))
                         for name in ("benchmark", "capabilities"))
    questions = to_multiple_choice(normalize(raw, capabilities), json.loads(DISTRACTORS.read_text(encoding="utf-8")))
    errors = validate_questions(questions)
    if errors:
        print("error: questions are invalid:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    out = project.questions_dir / f"{BENCHMARK}.json"
    write_json_atomic(out, questions)
    print(f"Wrote {len(questions)} questions to {out}")
    return cli_main(["--root", str(project.root), "validate", BENCHMARK])


if __name__ == "__main__":
    sys.exit(main())
