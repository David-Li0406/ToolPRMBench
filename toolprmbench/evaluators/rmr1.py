"""Evaluate gaotang/RM-R1-Qwen2.5-Instruct-7B.

RM-R1 is a reasoning pairwise judge: it classifies the task, optionally solves
it, then emits ``<answer>[[A]]</answer>`` or ``<answer>[[B]]</answer>``.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from ..cli import add_common_args, config_from_args
from ..core import EvalConfig, assign_order, run_evaluation, tool_summaries
from ._backends import load_vllm, vllm_chat_generate

SYSTEM_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the responses provided by two AI Chatbots "
    "to the Client's question displayed below.\n\n"
    "First, classify the task into one of two categories: <type>Reasoning</type> or <type>Chat</type>.\n"
    "- Use <type>Reasoning</type> for tasks that involve math, coding, or require domain knowledge, "
    "multi-step inference, logical deduction, or combining information to reach a conclusion.\n"
    "- Use <type>Chat</type> for tasks that involve open-ended or factual conversation, stylistic rewrites, "
    "safety questions, or general helpfulness requests without deep reasoning.\n\n"
    "If the task is Reasoning:\n"
    "1. Solve the Client's question yourself and present your final answer within <solution>...</solution> tags.\n"
    "2. Evaluate the two Chatbot responses based on correctness, completeness, and reasoning quality, "
    "referencing your own solution.\n"
    "3. Include your evaluation inside <eval>...</eval> tags, quoting or summarizing the Chatbots using:\n"
    "   - <quote_A>...</quote_A> for direct quotes from Chatbot A\n"
    "   - <summary_A>...</summary_A> for paraphrases of Chatbot A\n"
    "   - <quote_B>...</quote_B> for direct quotes from Chatbot B\n"
    "   - <summary_B>...</summary_B> for paraphrases of Chatbot B\n"
    "4. End with your final judgment in the format: <answer>[[A]]</answer> or <answer>[[B]]</answer>\n\n"
    "If the task is Chat:\n"
    "1. Generate evaluation criteria (rubric) tailored to the Client's question and context, "
    "enclosed in <rubric>...</rubric> tags.\n"
    "2. Assign weights to each rubric item based on their relative importance.\n"
    "3. Inside <rubric>, include a <justify>...</justify> section explaining your rubric choices.\n"
    "4. Compare both Chatbot responses according to the rubric.\n"
    "5. Provide your evaluation inside <eval>...</eval> tags, using the quote/summary tags above.\n"
    "6. End with your final judgment in the format: <answer>[[A]]</answer> or <answer>[[B]]</answer>\n\n"
    "Important Notes:\n"
    "- Be objective and base your evaluation only on the content of the responses.\n"
    "- Do not let response order, length, or Chatbot names affect your judgment.\n"
    "- Follow the response format strictly depending on the task type."
)

USER_PROMPT_TEMPLATE = (
    "[Client Question]\n{question}\n\n"
    "[The Start of Chatbot A's Response]\n{answer_a}\n[The End of Chatbot A's Response]\n\n"
    "[The Start of Chatbot B's Response]\n{answer_b}\n[The End of Chatbot B's Response]"
)


def _build_question(functions, history):
    history_parts = []
    for msg in history:
        content = msg["content"]
        if isinstance(content, list):
            content = json.dumps(content)
        history_parts.append(f"[{msg['role'].upper()}]: {content}")
    return (
        "A tool-use agent is solving a task. "
        "Given the available tools and conversation history below, "
        "determine which of the two candidate next actions is the correct one.\n\n"
        f"Available Tools:\n{json.dumps(tool_summaries(functions), indent=2)}\n\n"
        "Conversation History:\n" + "\n\n".join(history_parts)
    )


def _parse_choice(output):
    if not output:
        return None
    m = re.search(r"<answer>\s*\[\[([AB])\]\]\s*</answer>", output) or re.search(r"\[\[([AB])\]\]", output)
    return m.group(1) if m else None


def run(config: EvalConfig):
    rng = random.Random(config.seed)
    llm = load_vllm(config.model, dtype="auto", trust_remote_code=True)

    def process_item(example):
        answer_a, answer_b, gt_label = assign_order(
            example["action_chosen"], example["action_rejected"], "A", "B", rng
        )
        question = _build_question(example["functions"], example["history"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(
                question=question, answer_a=answer_a, answer_b=answer_b)},
        ]
        output = vllm_chat_generate(llm, messages, max_new_tokens=8192)

        predicted = _parse_choice(output)
        example["rmr1_output"] = output
        example["predicted_label"] = predicted
        example["ground_truth"] = gt_label
        example["correct"] = 1 if predicted == gt_label else 0
        return example

    return run_evaluation(config, process_item)


def main():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(model="gaotang/RM-R1-Qwen2.5-Instruct-7B")
    run(config_from_args(parser.parse_args()))


if __name__ == "__main__":
    main()
