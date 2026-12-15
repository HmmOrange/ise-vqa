"""scores.csv: one row per repeat (and their average), for reading a run at a glance."""

from __future__ import annotations

import csv
import io
import logging
import os
import time
from pathlib import Path
from statistics import mean
from typing import Any

log = logging.getLogger("ise_vqa")

FAILURE_COLUMNS = ("unparsed", "pipeline_error", "infra_error", "missing")
SCORE_FIELDS = ("score_all", "score_answered")


def scores_rows(summary: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Columns and rows of scores.csv, built from summary.json."""
    repeats = summary.get("repeats", [])
    eval_columns: list[str] = []
    for entry in repeats:
        for key, metric in entry.get("metrics", {}).items():
            names = [f"{key}.{field}" for field in SCORE_FIELDS]
            for qtype in metric.get("by_type", {}):
                names += [f"{key}.{qtype}.{field}" for field in SCORE_FIELDS]
            eval_columns += [name for name in names if name not in eval_columns]

    # Scores first, then volume and cost, failures last.
    columns = [
        "repeat",
        *eval_columns,
        "ok",
        "latency_avg_s",
        "latency_max_s",
        "tokens_input_total",
        "tokens_output_total",
        "tokens_input_avg",
        "tokens_output_avg",
        *FAILURE_COLUMNS,
    ]
    rows = [_repeat_row(entry) for entry in repeats]
    if len(rows) > 1:
        average: dict[str, Any] = {"repeat": "average"}
        for column in columns[1:]:
            values = [row[column] for row in rows if isinstance(row.get(column), (int, float))]
            if values:
                average[column] = mean(values)
        rows.append(average)
    return columns, [_rounded(row) for row in rows]


def write_scores_csv(run_dir: Path, summary: dict[str, Any]) -> None:
    columns, rows = scores_rows(summary)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = run_dir / "scores.csv"
    tmp = path.with_name(path.name + ".tmp")
    # utf-8-sig so Excel detects the encoding.
    tmp.write_text(buffer.getvalue(), encoding="utf-8-sig")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    tmp.unlink(missing_ok=True)
    print(f"Warning: could not update {path} (is it open in another program?). summary.json has the same numbers.")
    log.warning("could not update %s; it may be open in another program", path)


def _repeat_row(entry: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"repeat": entry["repeat"]}
    counts = entry.get("counts", {})
    for status in ("ok", *FAILURE_COLUMNS):
        row[status] = counts.get(status, 0)
    latency = entry.get("latency_s") or {}
    row["latency_avg_s"] = latency.get("avg")
    row["latency_max_s"] = latency.get("max")
    tokens = entry.get("tokens") or {}
    for direction in ("input", "output"):
        stats = tokens.get(direction) or {}
        row[f"tokens_{direction}_total"] = stats.get("total")
        row[f"tokens_{direction}_avg"] = stats.get("avg")
    for key, metric in entry.get("metrics", {}).items():
        for field in SCORE_FIELDS:
            row[f"{key}.{field}"] = metric.get(field)
        for qtype, by_type in metric.get("by_type", {}).items():
            for field in SCORE_FIELDS:
                row[f"{key}.{qtype}.{field}"] = by_type.get(field)
    return row


def _rounded(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for column, value in row.items():
        if isinstance(value, float):
            if "score" in column:
                value = round(value, 4)
            elif column.startswith("latency"):
                value = round(value, 3)
            else:
                value = round(value, 1)
        out[column] = value
    return out
