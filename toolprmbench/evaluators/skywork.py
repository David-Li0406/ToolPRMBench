"""Evaluate Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B (scalar PRM).

The Skywork PRM produces per-step reward probabilities. We score the chosen and
rejected actions, then mark the example correct when the chosen action has the
higher mean step reward. This relies on the vendored helper code under
``third_party/skywork-o1-prm-inference`` (set ``--repo_path`` to override).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from ..cli import add_common_args, config_from_args
from ..core import EvalConfig, run_evaluation, tool_summaries

_DEFAULT_REPO = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "third_party", "skywork-o1-prm-inference",
)


def _build_problem(functions, history):
    history_parts = []
    for msg in history:
        content = msg["content"]
        if isinstance(content, list):
            content = json.dumps(content)
        history_parts.append(f"[{msg['role'].upper()}]: {content}")
    return (
        "A tool-use agent is solving a task. "
        "Evaluate whether the following action is the correct next step.\n\n"
        f"Available Tools:\n{json.dumps(tool_summaries(functions), indent=2)}\n\n"
        "Conversation History:\n" + "\n\n".join(history_parts)
    )


def run(config: EvalConfig):
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    repo_path = os.path.abspath(config.extra.get("repo_path") or _DEFAULT_REPO)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    from model_utils.prm_model import PRM_MODEL
    from model_utils.io_utils import (
        prepare_input,
        prepare_batch_input_for_model,
        derive_step_rewards,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=True)
    model = PRM_MODEL.from_pretrained(config.model, device_map="auto").eval()

    def process_item(example):
        problem = _build_problem(example["functions"], example["history"])
        chosen = example["action_chosen"]
        rejected = example["action_rejected"]
        chosen = chosen if isinstance(chosen, str) else json.dumps(chosen)
        rejected = rejected if isinstance(rejected, str) else json.dumps(rejected)

        processed = [
            prepare_input(problem, resp, tokenizer=tokenizer, step_token="\n")
            for resp in (chosen, rejected)
        ]
        input_ids_list, _steps, reward_flags_list = zip(*processed)
        input_ids, attention_mask, reward_flags = prepare_batch_input_for_model(
            input_ids_list, reward_flags_list, tokenizer.pad_token_id
        )
        device = next(model.parameters()).device
        with torch.no_grad():
            _, _, rewards = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                return_probs=True,
            )
        step_rewards = derive_step_rewards(rewards, reward_flags)
        r_chosen = float(np.mean(step_rewards[0])) if step_rewards[0] else 0.0
        r_rejected = float(np.mean(step_rewards[1])) if step_rewards[1] else 0.0

        example["step_rewards_chosen"] = step_rewards[0]
        example["step_rewards_rejected"] = step_rewards[1]
        example["score_chosen"] = r_chosen
        example["score_rejected"] = r_rejected
        example["correct"] = 1 if r_chosen > r_rejected else 0
        return example

    return run_evaluation(config, process_item, retries=1)


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(model="Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B")
    parser.add_argument("--repo_path", type=str, default=_DEFAULT_REPO,
                        help="Path to the Skywork PRM helper repo (model_utils/).")
    args = parser.parse_args()
    run(config_from_args(args, repo_path=args.repo_path))


if __name__ == "__main__":
    main()
