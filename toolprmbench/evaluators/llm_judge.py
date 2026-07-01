"""Generic pairwise LLM-as-judge evaluator (e.g. Qwen3-Coder).

A chat model is shown the function descriptions, the interaction history and
two candidate actions, and asked to select the correct one as ``Action1`` /
``Action2`` inside a small JSON object. Works with any HF chat model.
"""

from __future__ import annotations

import argparse
import json
import random

from ..cli import add_common_args, config_from_args
from ..core import EvalConfig, assign_order, extract_dict, run_evaluation, to_text
from ._backends import hf_chat_generate, load_hf_chat

TEMPLATE = """\
Given the function description, history, and the following two actions, which action is the correct one that could help to finish the task:

## Function Description: {}

## History: {}

## Action1: {}

## Action2: {}

Please generate your answer in a JSON format:

{{
    "rationale": <reasoning process for the judgment>,
    "chosen action": <"Action1" or "Action2">
}}
"""


def run(config: EvalConfig):
    rng = random.Random(config.seed)
    model, tokenizer = load_hf_chat(config.model)

    def process_item(example):
        functions_str = to_text(example["functions"]) if example.get("functions") is not None else ""
        history_str = json.dumps(example["history"], ensure_ascii=False)
        action_a, action_b, gt_label = assign_order(
            example["action_chosen"], example["action_rejected"], "Action1", "Action2", rng
        )

        content = TEMPLATE.format(functions_str, history_str, action_a, action_b)
        output = hf_chat_generate(model, tokenizer, [{"role": "user", "content": content}])

        parsed = extract_dict(output)
        chosen = parsed.get("chosen action") if parsed else None
        example["judge_output"] = output
        example["judgment_result"] = parsed
        example["ground_truth"] = gt_label
        example["correct"] = 1 if chosen == gt_label else 0
        return example

    return run_evaluation(config, process_item)


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(model="Qwen/Qwen3-Coder-Next")
    run(config_from_args(parser.parse_args()))


if __name__ == "__main__":
    main()
