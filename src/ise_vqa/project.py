"""The repository root, the local configs/config.yaml, and paths derived from them."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import load_yaml
from .errors import UserError

LOCAL_CONFIG = Path("configs") / "config.yaml"  # machine paths and secrets, gitignored


def find_root(start: Path | None = None) -> Path:
    """Find the ise-vqa repository root: $ISE_VQA_ROOT, or the nearest parent with our pyproject.toml."""
    env_root = os.environ.get("ISE_VQA_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        pyproject = candidate / "pyproject.toml"
        if pyproject.is_file() and 'name = "ise-vqa"' in pyproject.read_text(encoding="utf-8"):
            return candidate
    raise UserError(
        "Could not find the ise-vqa repository root. Run the command inside the repository, "
        "or set ISE_VQA_ROOT."
    )


@dataclass
class Project:
    root: Path
    config: dict[str, Any]
    config_path: Path | None  # None when no configs/config.yaml exists

    @classmethod
    def load(cls, root: str | Path | None = None, config_path: str | Path | None = None) -> "Project":
        root_path = Path(root).resolve() if root else find_root()
        if config_path is None:
            path = root_path / LOCAL_CONFIG
            if not path.exists():
                return cls(root_path, {}, None)
        else:
            path = Path(config_path)
            if not path.is_absolute():
                path = Path.cwd() / path
            if not path.exists():
                raise UserError(f"Config file not found: {path}")
        return cls(root_path, load_yaml(path), path)

    @property
    def config_label(self) -> str:
        if self.config_path is None:
            return "configs/config.yaml (not created yet: copy configs/config.example.yaml)"
        return str(self.config_path)

    def _configured_path(self, key: str, default: str) -> Path:
        value = (self.config.get("paths") or {}).get(key) or default
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else self.root / path

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def data_dir(self) -> Path:
        return self._configured_path("data", "data")

    @property
    def questions_dir(self) -> Path:
        return self.data_dir / "questions" / "normalized"

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def outputs_dir(self) -> Path:
        return self._configured_path("outputs", "outputs")

    @property
    def adapters_dir(self) -> Path:
        return self._configured_path("adapters", "adapters")

    @property
    def pipelines_dir(self) -> Path:
        return self.root / "pipelines"
