"""Evaluate the ToolPRM-Base / ToolPRM-GRPO family (pairwise PRM).

These models are served behind an OpenAI-compatible (vLLM) endpoint and prompted
with a minimal pairwise template; the answer is a bare ``action_1`` / ``action_2``.

Serve the model first, e.g.::

    python -m vllm.entrypoints.openai.api_server \\
        --model wjldw/ToolPRM-Base-v4 --port 8001 --trust-remote-code
    export TOOLPRM_BASE_URL=http://localhost:8001/v1
"""

from __future__ import annotations

import argparse
import random

from ..cli import add_common_args, config_from_args
from ..core import EvalConfig, assign_order, format_history, run_evaluation_concurrent, to_text
from ..generation import get_generate_fn

TEMPLATE = (
    "Given the interaction history, function description and two actions, which "
    "action is the correct intermidiate step that could help in finishing the task:\n"
    "## history: {history}\n\n"
    "## function description: {functions}\n\n"
    "## action_1: {action_1}\n\n"
    "## action_2: {action_2}\n\n"
    "Please only generate action_1 or action_2 as the final answer.\n"
)


def _parse_choice(text):
    text = (text or "").lower()
    if "action_1" in text and "action_2" not in text:
        return "action_1"
    if "action_2" in text and "action_1" not in text:
        return "action_2"
    if "action 1" in text:
        return "action_1"
    if "action 2" in text:
        return "action_2"
    return "unknown"


def run(config: EvalConfig):
    rng = random.Random(config.seed)
    generate = get_generate_fn(config.model)

    def process_item(example):
        action_1, action_2, gt_label = assign_order(
            example["action_chosen"], example["action_rejected"], "action_1", "action_2", rng
        )
        prompt = TEMPLATE.format(
            history=format_history(example.get("history", [])),
            functions=to_text(example.get("functions", "")) if example.get("functions") else "",
            action_1=action_1,
            action_2=action_2,
        )
        output = generate(model=config.model, messages=[{"role": "user", "content": prompt}])

        predicted = _parse_choice(output)
        example["response"] = output
        example["judgment_result"] = {"chosen action": predicted}
        example["ground_truth"] = gt_label
        example["correct"] = 1 if predicted == gt_label else 0
        return example

    return run_evaluation_concurrent(config, process_item, workers=config.extra.get("proc_num", 8))


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(model="wjldw/ToolPRM-Base-v4")
    parser.add_argument("--proc_num", type=int, default=8)
    args = parser.parse_args()
    run(config_from_args(args, proc_num=args.proc_num))


if __name__ == "__main__":
    main()
