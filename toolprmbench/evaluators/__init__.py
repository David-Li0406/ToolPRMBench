"""Evaluator registry.

Every evaluator module exposes ``run(config: EvalConfig)`` and a ``main()``
entry point. ``toolprmbench.evaluate`` dispatches to them by name.
"""

from __future__ import annotations

import importlib
from typing import Callable

from ..core import EvalConfig

EVALUATORS = {
    "llm_judge": "toolprmbench.evaluators.llm_judge",
    "toolprm": "toolprmbench.evaluators.toolprm",
    "toolprm_cot": "toolprmbench.evaluators.toolprm_cot",
    "toolace": "toolprmbench.evaluators.toolace",
    "xlam": "toolprmbench.evaluators.xlam",
    "nemotron": "toolprmbench.evaluators.nemotron",
    "rmr1": "toolprmbench.evaluators.rmr1",
    "rrm": "toolprmbench.evaluators.rrm",
    "skywork": "toolprmbench.evaluators.skywork",
}


def get_runner(name: str) -> Callable[[EvalConfig], list]:
    if name not in EVALUATORS:
        raise KeyError(f"Unknown evaluator '{name}'. Known: {sorted(EVALUATORS)}")
    module = importlib.import_module(EVALUATORS[name])
    return module.run
