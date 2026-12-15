"""Parsing question selections such as "42", "10-50" and "1-5,9,20-25"."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .errors import UserError


def parse_ids(text: str) -> list[int]:
    """Parse a selection into a sorted list of unique IDs. Ranges include both ends."""
    ids: set[int] = set()
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, _, end_text = part.partition("-")
            start, end = _parse_int(start_text, text), _parse_int(end_text, text)
            if start > end:
                raise UserError(f"Invalid range '{part}' in '{text}': the start is after the end")
            ids.update(range(start, end + 1))
        else:
            ids.add(_parse_int(part, text))
    if not ids:
        raise UserError(f"No question IDs in '{text}'")
    return sorted(ids)


def read_ids_file(path: str | Path) -> list[int]:
    """Read IDs from a file: one ID, range or comma list per line; '#' starts a comment."""
    path = Path(path)
    if not path.is_file():
        raise UserError(f"IDs file not found: {path}")
    ids: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.update(parse_ids(line))
    if not ids:
        raise UserError(f"No question IDs in {path}")
    return sorted(ids)


def select_questions(
    questions: list[dict[str, Any]],
    ids: Iterable[int] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Keep the questions with the given IDs (in benchmark order), then the first `limit`."""
    selected = questions
    if ids is not None:
        wanted = set(ids)
        known = {q["id"] for q in questions}
        unknown = sorted(wanted - known)
        if unknown:
            shown = ", ".join(map(str, unknown[:10])) + (" …" if len(unknown) > 10 else "")
            raise UserError(
                f"{len(unknown)} selected ID(s) are not in the benchmark: {shown} "
                f"(IDs go from {min(known)} to {max(known)})"
            )
        selected = [q for q in questions if q["id"] in wanted]
    if limit is not None:
        if limit < 1:
            raise UserError("--limit must be at least 1")
        selected = selected[:limit]
    if not selected:
        raise UserError("The selection contains no questions")
    return selected


def _parse_int(value: str, whole: str) -> int:
    value = value.strip()
    if not value.isdigit():
        raise UserError(
            f"Invalid question IDs '{whole}': expected IDs like 42, 10-50 or 1-5,9,20-25"
        )
    return int(value)
