"""Loading YAML config files: environment variables, merging and redaction."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from .errors import UserError

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")

_SECRET_KEYS = {"api_key", "apikey", "password", "secret", "token", "access_token"}
_SECRET_SUFFIXES = ("_api_key", "_password", "_secret", "_token")

REDACTED = "***"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping and expand ${VAR} and ${VAR:-default} in its strings."""
    path = Path(path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise UserError(f"Could not parse {path}: {exc}") from exc
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise UserError(f"{path} must contain a YAML mapping at the top level")
    return expand_env(payload)


def expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        resolved = os.environ.get(name)
        if resolved is None:
            resolved = default if default is not None else ""
        return resolved

    expanded = _ENV_PATTERN.sub(replace, value)
    if _ENV_PATTERN.fullmatch(value) and expanded == "":
        return None
    return expanded


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def is_secret_key(key: str) -> bool:
    lowered = str(key).lower()
    return lowered in _SECRET_KEYS or lowered.endswith(_SECRET_SUFFIXES)


def redact(value: Any) -> Any:
    """Copy of a config with secret values replaced by ***."""
    if isinstance(value, dict):
        return {
            key: (REDACTED if is_secret_key(key) and item not in (None, "") else redact(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value
