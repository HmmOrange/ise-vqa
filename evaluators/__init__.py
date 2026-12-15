"""Evaluators score normalized predictions against ground-truth answers.

Each module in this package registers its evaluator types with @register. A new
evaluator only needs a new module here and a config in configs/evaluators/.
"""

import importlib
import pkgutil

from .base import EvaluationError, Evaluator, available_types, get_evaluator_class, register

for _module in pkgutil.iter_modules(__path__):
    if _module.name != "base" and not _module.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_module.name}")

__all__ = ["EvaluationError", "Evaluator", "available_types", "get_evaluator_class", "register"]
