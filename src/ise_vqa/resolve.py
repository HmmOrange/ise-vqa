"""Turning names (pipeline, model profile, evaluator) into resolved configs.

Tracked settings come from configs/; machine-specific ones from the local config.yaml.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import evaluators as evaluator_registry

from .config import load_yaml
from .errors import UserError
from .project import Project


def _names_in(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return sorted(path.stem for path in directory.glob("*.yaml"))


def list_pipelines(project: Project) -> list[str]:
    return _names_in(project.configs_dir / "pipelines")


def list_evaluators(project: Project) -> list[str]:
    return _names_in(project.configs_dir / "evaluators")


def list_models(project: Project) -> list[str]:
    return sorted((project.config.get("models") or {}).keys())


# --- pipelines ---------------------------------------------------------------


def load_pipeline(project: Project, name: str) -> dict[str, Any]:
    path = project.configs_dir / "pipelines" / f"{name}.yaml"
    if not path.is_file():
        available = ", ".join(list_pipelines(project)) or "none"
        raise UserError(f"Unknown pipeline '{name}': {path} not found. Available: {available}")
    data = load_yaml(path)
    adapter = str(data.get("adapter") or name)
    script = project.adapters_dir / adapter / "adapter.py"
    if not script.is_file():
        raise UserError(f"Pipeline '{name}' uses adapter '{adapter}', but {script} does not exist")
    models = data.get("models") or {}
    if not isinstance(models, dict):
        raise UserError(f"{path}: 'models' must map a role (e.g. llm) to a model profile name")
    params = data.get("params") or {}
    if not isinstance(params, dict):
        raise UserError(f"{path}: 'params' must be a mapping")
    return {
        "name": name,
        "adapter": adapter,
        "environment": data.get("environment"),
        "models": {str(role): str(profile) for role, profile in models.items()},
        "params": params,
    }


def resolve_environment(project: Project, pipeline: dict[str, Any]) -> dict[str, Any]:
    """How to start the adapter: the command prefix (Python interpreter) and extra env vars."""
    if pipeline.get("environment") == "runner":
        return {"command": [sys.executable], "env": {}}
    name = pipeline["name"]
    environment = (project.config.get("environments") or {}).get(name)
    if not environment:
        raise UserError(
            f"No environment for pipeline '{name}' in {project.config_label}.\n"
            f"Set it up following the pipeline's own guide, then add:\n"
            f"  environments:\n    {name}:\n      python: path/to/its/python"
        )
    if environment.get("launch"):
        command = [str(part) for part in environment["launch"]]
    elif environment.get("python"):
        python = Path(str(environment["python"])).expanduser()
        if not python.is_absolute():
            python = project.root / python
        command = [str(python)]
    else:
        raise UserError(f"environments.{name} in {project.config_label} needs 'python' or 'launch'")
    env = {str(key): str(value) for key, value in (environment.get("env") or {}).items()}
    return {"command": command, "env": env}


# --- model profiles ----------------------------------------------------------


def resolve_model(project: Project, profile: str, used_by: str) -> dict[str, Any]:
    models = project.config.get("models") or {}
    if profile not in models:
        available = ", ".join(sorted(models)) or "none"
        raise UserError(
            f"Model profile '{profile}' (used by {used_by}) is not defined under 'models' in "
            f"{project.config_label}. Defined profiles: {available}"
        )
    return dict(models[profile])


# --- evaluators --------------------------------------------------------------


def parse_evaluator_ref(ref: str) -> tuple[str, str | None]:
    """'llm_judge@gpt4o' -> ('llm_judge', 'gpt4o'); 'exact_match' -> ('exact_match', None)."""
    name, _, model = str(ref).partition("@")
    if not name or (model == "" and "@" in str(ref)):
        raise UserError(f"Invalid evaluator '{ref}': use <evaluator> or <evaluator>@<model profile>")
    return name, model or None


def load_evaluator(project: Project, ref: str) -> dict[str, Any]:
    name, model_override = parse_evaluator_ref(ref)
    path = project.configs_dir / "evaluators" / f"{name}.yaml"
    if not path.is_file():
        available = ", ".join(list_evaluators(project)) or "none"
        raise UserError(f"Unknown evaluator '{name}': {path} not found. Available: {available}")
    data = load_yaml(path)
    type_name = str(data.get("type") or name)
    try:
        cls = evaluator_registry.get_evaluator_class(type_name)
    except KeyError:
        available = ", ".join(evaluator_registry.available_types())
        raise UserError(
            f"{path}: unknown evaluator type '{type_name}'. Types in evaluators/: {available}"
        ) from None
    model = model_override or data.get("model")
    if cls.uses_model and not model:
        raise UserError(
            f"Evaluator '{name}' needs a model: set 'model' in {path} or use {name}@<model profile>"
        )
    if not cls.uses_model and model:
        raise UserError(f"Evaluator '{name}' ({type_name}) does not use a model, so '@{model}' has no effect")
    if model:
        resolve_model(project, str(model), f"evaluator '{name}'")  # fail early if undefined
    question_types = data.get("question_types") or list(cls.default_question_types)
    return {
        "key": f"{name}@{model}" if model else name,
        "name": name,
        "type": type_name,
        "model": str(model) if model else None,
        "question_types": list(question_types),
        "params": dict(data.get("params") or {}),
    }


def default_evaluators(project: Project, benchmark: str) -> list[str]:
    path = project.configs_dir / "benchmarks" / f"{benchmark}.yaml"
    refs = load_yaml(path).get("evaluators") if path.is_file() else None
    if not refs:
        raise UserError(
            f"No default evaluators for benchmark '{benchmark}': add 'evaluators:' to {path}, "
            f"or pass --evaluator"
        )
    return [str(ref) for ref in refs]


# --- the whole run -----------------------------------------------------------


def resolve_run_config(project: Project, pipeline_name: str, evaluator_refs: list[str]) -> dict[str, Any]:
    """Everything a run needs, with secrets. Redact before writing it anywhere."""
    pipeline = load_pipeline(project, pipeline_name)
    models = {
        profile: resolve_model(project, profile, f"pipeline '{pipeline_name}'")
        for profile in sorted(set(pipeline["models"].values()))
    }
    evaluators = [load_evaluator(project, ref) for ref in evaluator_refs]
    keys = [evaluator["key"] for evaluator in evaluators]
    if len(keys) != len(set(keys)):
        raise UserError(f"The same evaluator is selected twice: {', '.join(keys)}")
    return {
        "pipeline": {key: value for key, value in pipeline.items() if key != "environment"},
        "models": models,
        "environment": resolve_environment(project, pipeline),
        "evaluators": evaluators,
    }
