"""Evaluate Salesforce/xLAM-7b-r as an A/B action selector.

xLAM is prompted in its native task/tools/format blocks and asked to emit
``{"thought": ..., "chosen_action": "A"|"B"}``.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from ..cli import add_common_args, config_from_args
from ..core import EvalConfig, assign_order, run_evaluation
from ._backends import hf_chat_generate, load_hf_chat

TASK_INSTRUCTION = (
    "Two candidate next actions (Action A and Action B) are provided for the current "
    "tool-use task. Based on the conversation history and available tools, select the "
    "action that is the correct next step."
)
FORMAT_INSTRUCTION = (
    'Output JSON in the following format:\n'
    '{"thought": "brief reasoning for your choice", "chosen_action": "A" or "B"}'
)


def _convert_tool(func):
    api_names = func.get("api_names", [])
    name = api_names[-1] if api_names else "unknown"
    params = func.get("parameters", {}).get("properties", {}) if "parameters" in func else {}
    return {"name": name, "description": func.get("description", ""), "parameters": params}


def _history_to_steps(history):
    if not history:
        return "", []
    query = ""
    for msg in reversed(history):
        if msg["role"] == "user":
            query = msg["content"]
            break
    steps = []
    i = 0
    current_user_input = ""
    while i < len(history) - 1:
        msg = history[i]
        if msg["role"] == "user":
            current_user_input = msg["content"]
            i += 1
        elif msg["role"] == "assistant":
            content = msg["content"]
            if isinstance(content, list):
                tool_calls = []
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
                            tool_calls.append({"name": func_name, "arguments": params})
                next_obs = ""
                if i + 1 < len(history) - 1 and history[i + 1]["role"] == "tool":
                    next_obs = history[i + 1]["content"]
                    i += 1
                steps.append({
                    "step_id": len(steps),
                    "thought": "",
                    "tool_calls": tool_calls,
                    "next_observation": next_obs,
                    "user_input": current_user_input,
                })
            i += 1
        else:
            i += 1
    return query, steps


def _action_to_json(action):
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
                name, args = action, {}
        except Exception:
            name, args = action, {}
    else:
        name, args = str(action), {}
    return json.dumps({"thought": "", "tool_calls": [{"name": name, "arguments": args}]})


def _build_prompt(functions, history, action_a, action_b):
    tools = [_convert_tool(f) for f in functions] if functions else []
    query, steps = _history_to_steps(history)
    prompt = f"[BEGIN OF TASK INSTRUCTION]\n{TASK_INSTRUCTION}\n[END OF TASK INSTRUCTION]\n\n"
    prompt += f"[BEGIN OF AVAILABLE TOOLS]\n{json.dumps(tools)}\n[END OF AVAILABLE TOOLS]\n\n"
    prompt += f"[BEGIN OF FORMAT INSTRUCTION]\n{FORMAT_INSTRUCTION}\n[END OF FORMAT INSTRUCTION]\n\n"
    prompt += f"[BEGIN OF QUERY]\n{query}\n[END OF QUERY]\n\n"
    if steps:
        prompt += f"[BEGIN OF HISTORY STEPS]\n{json.dumps(steps)}\n[END OF HISTORY STEPS]\n\n"
    prompt += (
        "[BEGIN OF CANDIDATE ACTIONS]\n"
        f"Action A: {action_a}\nAction B: {action_b}\n"
        "[END OF CANDIDATE ACTIONS]"
    )
    return prompt


def _parse_choice(output):
    if not output:
        return None
    try:
        parsed = json.loads(output.strip())
        val = str(parsed.get("chosen_action", "")).strip().upper()
        if val in ("A", "B"):
            return val
    except Exception:
        pass
    for pattern in (r'\bchosen_action["\s:]+([AB])', r"\b([AB])\b"):
        m = re.search(pattern, output, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return None


def run(config: EvalConfig):
    rng = random.Random(config.seed)
    model, tokenizer = load_hf_chat(config.model, trust_remote_code=True)

    def process_item(example):
        action_a, action_b, gt_label = assign_order(
            _action_to_json(example["action_chosen"]),
            _action_to_json(example["action_rejected"]),
            "A", "B", rng,
        )
        prompt = _build_prompt(example["functions"], example["history"], action_a, action_b)
        output = hf_chat_generate(model, tokenizer, [{"role": "user", "content": prompt}], max_new_tokens=512)

        predicted = _parse_choice(output) or rng.choice(["A", "B"])
        example["xlam_output"] = output
        example["predicted_label"] = predicted
        example["ground_truth"] = gt_label
        example["correct"] = 1 if predicted == gt_label else 0
        return example

    return run_evaluation(config, process_item)


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(model="Salesforce/xLAM-7b-r")
    run(config_from_args(parser.parse_args()))


if __name__ == "__main__":
    main()
