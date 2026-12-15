"""Reading and atomically writing JSON/YAML files."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import yaml


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: str | Path, data: Any) -> None:
    """Write to a temporary file, then rename it over the target.

    A crash never leaves a half-written file. On Windows the rename can fail
    briefly while another process is reading the target, so it is retried.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    _replace_with_retry(tmp, path)


def write_yaml(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    _replace_with_retry(tmp, path)


def _replace_with_retry(src: Path, dst: Path, attempts: int = 50) -> None:
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)
