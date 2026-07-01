"""Evaluate ToolPRM-CoT (chain-of-thought PRM).

The CoT PRM outputs a short rationale plus a ``winning_action`` field in JSON.
Served the same way as :mod:`toolprmbench.evaluators.toolprm` (set
``TOOLPRM_BASE_URL`` to the vLLM endpoint).
"""

from __future__ import annotations

import argparse
import random

from ..cli import add_common_args, config_from_args
from ..core import EvalConfig, assign_order, extract_dict, run_evaluation_concurrent, to_text
from ..generation import get_generate_fn

PROMPT_TEMPLATE = """
You are an expert evaluator.

You are given:
- an interaction history,
- available tool / function descriptions,
- and two candidate assistant actions.

Your task is to:
Produce a concise chain-of-thought style rationale (2-6 sentences) that explains, step by step,
which of the two actions is better given the golden trajectory and conversation history.
Also indicate the winning action as "action_1" or "action_2".

Schema (you MUST output JSON following this schema):
{{
  "rationale": "concise stepwise rationale (2-6 sentences)",
  "winning_action": "action_1|action_2"
}}

Now INPUT:
available_tools:
{tool_desc}

history:
{history}

action_1:
{action_1}

action_2:
{action_2}
"""


def _extract_tool_description(item):
    for key in ("function_description", "tool_description", "tools", "functions", "available_tools"):
        if key in item:
            return to_text(item[key])
    return ""


def run(config: EvalConfig):
    rng = random.Random(config.seed)
    generate = get_generate_fn(config.model)

    def process_item(example):
        action_1, action_2, gt_label = assign_order(
            example["action_chosen"], example["action_rejected"], "action_1", "action_2", rng
        )
        prompt = PROMPT_TEMPLATE.format(
            tool_desc=_extract_tool_description(example),
            history=to_text(example.get("history", [])),
            action_1=action_1,
            action_2=action_2,
        )
        output = generate(model=config.model, messages=[{"role": "user", "content": prompt}])

        parsed = extract_dict(output)
        predicted = parsed.get("winning_action") if parsed else "unknown"
        example["response"] = output
        example["judgment_result"] = {"chosen action": predicted}
        example["ground_truth"] = gt_label
        example["correct"] = 1 if predicted == gt_label else 0
        return example

    return run_evaluation_concurrent(config, process_item, workers=config.extra.get("proc_num", 8))


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(model="wjldw/ToolPRM-CoT-v4")
    parser.add_argument("--proc_num", type=int, default=8)
    args = parser.parse_args()
    run(config_from_args(args, proc_num=args.proc_num))


if __name__ == "__main__":
    main()
