"""Evaluate nvidia/Llama-3_3-Nemotron-Super-49B-GenRM.

Nemotron GenRM compares two responses presented under its special
``response_1`` / ``response_2`` roles and emits a ranking score (1-6):
1-3 favours response_1, 4-6 favours response_2.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from ..cli import add_common_args, config_from_args
from ..core import EvalConfig, assign_order, run_evaluation
from ._backends import load_vllm, vllm_chat_generate


def _build_messages(functions, history, action_1, action_2):
    if functions:
        tools_context = "Available tools for this task:\n" + json.dumps(
            [
                {
                    "name": (f.get("api_names") or ["unknown"])[-1],
                    "description": f.get("description", ""),
                    "parameters": f.get("parameters", {}),
                }
                for f in functions
            ],
            indent=2,
        )
    else:
        tools_context = ""

    messages = []
    first_user = True
    for msg in history:
        role, content = msg["role"], msg["content"]
        if isinstance(content, list):
            content = json.dumps(content)
        if role == "user":
            if first_user:
                content = tools_context + "\n\n" + content
                first_user = False
            messages.append({"role": "user", "content": content})
        elif role == "assistant":
            messages.append({"role": "assistant", "content": content})
        elif role == "tool":
            tool_result = content if isinstance(content, str) else json.dumps(content)
            messages.append({"role": "user", "content": f"[Tool Result]: {tool_result}"})

    if not messages or messages[-1]["role"] != "user":
        messages.append({
            "role": "user",
            "content": "Based on the conversation above, evaluate the following two actions.",
        })
    messages.append({"role": "response_1", "content": action_1})
    messages.append({"role": "response_2", "content": action_2})
    return messages


def _parse_ranking(output):
    if not output:
        return None
    if "</think>" in output:
        output = output.split("</think>", 1)[-1]
    m = re.search(
        r"\[The Begin of Ranking Score\].*?\\boxed\{(\d+)\}.*?\[The End of Ranking Score\]",
        output, re.DOTALL,
    )
    if m:
        return int(m.group(1))
    for b in reversed(re.findall(r"\\boxed\{([^}]+)\}", output)):
        b = b.strip()
        if re.match(r"^\d+$", b):
            return int(b)
    return None


def run(config: EvalConfig):
    rng = random.Random(config.seed)
    llm = load_vllm(
        config.model,
        dtype="bfloat16",
        tensor_parallel_size=config.extra.get("tp_size", 4),
        trust_remote_code=True,
    )

    def process_item(example):
        action_1, action_2, gt_label = assign_order(
            example["action_chosen"], example["action_rejected"], "response_1", "response_2", rng
        )
        messages = _build_messages(example["functions"], example["history"], action_1, action_2)
        output = vllm_chat_generate(llm, messages, max_new_tokens=8192)

        ranking = _parse_ranking(output)
        predicted = None
        if ranking is not None:
            predicted = "response_1" if ranking <= 3 else "response_2"
        example["nemotron_output"] = output
        example["ranking_score"] = ranking
        example["predicted_label"] = predicted
        example["ground_truth"] = gt_label
        example["correct"] = 1 if predicted == gt_label else 0
        return example

    return run_evaluation(config, process_item)


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(model="nvidia/Llama-3_3-Nemotron-Super-49B-GenRM")
    parser.add_argument("--tp_size", type=int, default=4)
    args = parser.parse_args()
    run(config_from_args(args, tp_size=args.tp_size))


if __name__ == "__main__":
    main()
