"""Unified evaluation entry point.

Dispatches to any registered evaluator. You can either name the evaluator and
model explicitly::

    python -m toolprmbench.evaluate --evaluator rmr1 \\
        --model gaotang/RM-R1-Qwen2.5-Instruct-7B --dataset bfcl

or reference a model from the registry, which fills in both for you::

    python -m toolprmbench.evaluate --model-key ToolPRM-Base-v4 --dataset bfcl

Run ``--list`` to see every registered model and evaluator.
"""

from __future__ import annotations

import argparse
import sys

from . import models
from .cli import add_common_args, config_from_args
from .evaluators import EVALUATORS, get_runner


def _print_registry() -> None:
    print("Evaluators:")
    for name in sorted(EVALUATORS):
        print(f"  - {name}")
    print("\nModels (use --model-key):")
    for spec in models.ALL_MODELS:
        print(f"  - {spec.key:22s} evaluator={spec.evaluator:12s} hf_id={spec.hf_id}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="List registered evaluators/models and exit.")
    parser.add_argument("--evaluator", type=str, default=None, choices=sorted(EVALUATORS))
    parser.add_argument("--model-key", type=str, default=None,
                        help="A key from toolprmbench.models (sets --evaluator and --model).")
    # Common args (--model becomes optional here; resolved from --model-key if omitted).
    add_common_args(parser)
    for action in parser._actions:
        if action.dest == "model":
            action.required = False
    # Optional evaluator-specific extras, forwarded via EvalConfig.extra.
    parser.add_argument("--proc_num", type=int, default=8)
    parser.add_argument("--tp_size", type=int, default=4)
    parser.add_argument("--repo_path", type=str, default=None)

    args = parser.parse_args(argv)

    if args.list:
        _print_registry()
        return

    evaluator = args.evaluator
    if args.model_key:
        spec = models.get(args.model_key)
        evaluator = evaluator or spec.evaluator
        args.model = args.model or spec.hf_id
    if not evaluator:
        parser.error("Provide --evaluator (or --model-key to infer it).")
    if not args.model:
        parser.error("Provide --model (or --model-key to infer it).")

    config = config_from_args(
        args, proc_num=args.proc_num, tp_size=args.tp_size, repo_path=args.repo_path
    )
    get_runner(evaluator)(config)


if __name__ == "__main__":
    sys.exit(main())
