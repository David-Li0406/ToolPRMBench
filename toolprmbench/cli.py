"""Argument parsing shared by every evaluator entry point."""

from __future__ import annotations

import argparse

from .core import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, DEFAULT_SEED, EvalConfig


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", type=str, required=True, help="HF id or local path of the model.")
    parser.add_argument("--dataset", type=str, default="bfcl",
                        help="One of GTA / tooltalk / bfcl / ToolSandbox.")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results_dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N examples (debugging).")
    return parser


def config_from_args(args: argparse.Namespace, **extra) -> EvalConfig:
    return EvalConfig(
        model=args.model,
        dataset=args.dataset,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        limit=args.limit,
        extra=extra,
    )
