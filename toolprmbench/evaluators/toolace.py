"""Evaluate Team-ACE/ToolACE-8B as an A/B action selector.

ToolACE is a tool-use LLM. We render the two candidate actions in its native
``[func_name(params)]`` format and ask it to output only ``A`` or ``B``.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from ..cli import add_common_args, config_from_args
from ..core import EvalConfig, assign_order, run_evaluation
from ._backends import hf_chat_generate, load_hf_chat

SYSTEM_PROMPT = (
    "You are an expert in evaluating tool-use actions. "
    "You are given a question, a set of available functions, a conversation history, "
    "and two candidate next actions (Action A and Action B).\n"
    "Select the action that is the correct next step.\n"
    "Here is a list of functions in JSON format that you can invoke.\n{functions}\n"
)


def _convert_function(func):
    api_names = func.get("api_names", [])
    return {
        "name": api_names[-1] if api_names else "unknown",
        "description": func.get("description", ""),
        "arguments": func.get("parameters", {}),
    }


def _assistant_content_to_str(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        calls = []
        for action in content:
            if isinstance(action, dict):
                for func_name, params_val in action.items():
                    if isinstance(params_val, str):
                        try:
                            params = json.loads(params_val)
                        except Exception:
                            params = {}
                    elif isinstance(params_val, dict):
                        params = params_val
                    else:
                        params = {}
                    params_str = ", ".join(f"{k}={json.dumps(v)}" for k, v in params.items())
                    calls.append(f"[{func_name}({params_str})]")
        return " ".join(calls) if calls else str(content)
    return str(content)


def _action_to_str(action):
    if isinstance(action, dict):
        name = action.get("name", "")
        args = action.get("arguments", action.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
    elif isinstance(action, str):
        try:
            parsed = json.loads(action)
            if isinstance(parsed, dict):
                name = parsed.get("name", "")
                args = parsed.get("arguments", parsed.get("parameters", {}))
            else:
                return action
        except Exception:
            return action
    else:
        return str(action)
    if isinstance(args, dict):
        params_str = ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items())
    else:
        params_str = ""
    return f"[{name}({params_str})]"


def _build_messages(functions, history, action_a, action_b):
    funcs = [_convert_function(f) for f in functions] if functions else []
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(functions=json.dumps(funcs, indent=2))}]
    for msg in history:
        role, content = msg["role"], msg["content"]
        if role == "user":
            messages.append({"role": "user", "content": content})
        elif role == "assistant":
            messages.append({"role": "assistant", "content": _assistant_content_to_str(content)})
        elif role == "tool":
            tool_result = content if isinstance(content, str) else json.dumps(content)
            messages.append({"role": "user", "content": f"[Tool Result]: {tool_result}"})
    messages.append({
        "role": "user",
        "content": (
            "Two candidate next actions are:\n"
            f"Action A: {action_a}\nAction B: {action_b}\n\n"
            "Which action is the correct next step? Output only A or B."
        ),
    })
    return messages


def _parse_choice(output):
    if not output:
        return None
    m = re.search(r"\b([AB])\b", output.strip())
    return m.group(1).upper() if m else None


def run(config: EvalConfig):
    rng = random.Random(config.seed)
    model, tokenizer = load_hf_chat(config.model, trust_remote_code=True)

    def process_item(example):
        action_a, action_b, gt_label = assign_order(
            _action_to_str(example["action_chosen"]),
            _action_to_str(example["action_rejected"]),
            "A", "B", rng,
        )
        messages = _build_messages(example["functions"], example["history"], action_a, action_b)
        output = hf_chat_generate(model, tokenizer, messages, max_new_tokens=64)

        predicted = _parse_choice(output) or rng.choice(["A", "B"])
        example["toolace_output"] = output
        example["predicted_label"] = predicted
        example["ground_truth"] = gt_label
        example["correct"] = 1 if predicted == gt_label else 0
        return example

    return run_evaluation(config, process_item)


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(model="Team-ACE/ToolACE-8B")
    run(config_from_args(parser.parse_args()))


if __name__ == "__main__":
    main()
