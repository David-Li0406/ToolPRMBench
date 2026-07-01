"""Registry of models benchmarked in ToolPRMBench.

Each entry maps a short key to the Hugging Face id and the evaluator that knows
how to prompt and score it. This is the single source of truth used by the
launch scripts and the documentation table in the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    evaluator: str
    family: str  # "toolprm" | "specialized-prm" | "general-prm" | "llm-judge"
    notes: str = ""


# --------------------------------------------------------------------------- #
# Tool-using specialized PRMs trained for this benchmark (ToolPRM family).
# Weights: https://huggingface.co/wjldw
# --------------------------------------------------------------------------- #
TOOLPRM_MODELS: List[ModelSpec] = [
    ModelSpec(
        key="ToolPRM-Base-v4",
        hf_id="wjldw/ToolPRM-Base-v4",
        evaluator="toolprm",
        family="toolprm",
        notes="Pairwise base PRM (SFT).",
    ),
    ModelSpec(
        key="ToolPRM-CoT-v4",
        hf_id="wjldw/ToolPRM-CoT-v4",
        evaluator="toolprm_cot",
        family="toolprm",
        notes="Chain-of-thought PRM emitting a rationale + winning action.",
    ),
    ModelSpec(
        key="ToolPRM-GRPO-v4",
        hf_id="wjldw/ToolPRM-GRPO-v4",
        evaluator="toolprm",
        family="toolprm",
        notes="GRPO-tuned PRM, evaluated with the base pairwise template.",
    ),
    ModelSpec(
        key="ToolPRM-GRPO-synthesis",
        hf_id="wjldw/ToolPRM-GRPO-synthesis",
        evaluator="toolprm",
        family="toolprm",
        notes="GRPO PRM trained on synthesized data, base pairwise template.",
    ),
]

# --------------------------------------------------------------------------- #
# Baselines: general-purpose / specialized reward models and LLM judges.
# --------------------------------------------------------------------------- #
BASELINE_MODELS: List[ModelSpec] = [
    ModelSpec("Skywork-PRM", "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B", "skywork", "general-prm",
              "Scalar PRM; scores each action and picks the higher reward."),
    ModelSpec("RM-R1", "gaotang/RM-R1-Qwen2.5-Instruct-7B", "rmr1", "general-prm",
              "Reasoning pairwise judge emitting <answer>[[A/B]]</answer>."),
    ModelSpec("RRM-7B", "Reward-Reasoning/RRM-7B", "rrm", "general-prm",
              "Pairwise judge emitting \\boxed{Assistant 1/2}."),
    ModelSpec("Nemotron-GenRM", "nvidia/Llama-3_3-Nemotron-Super-49B-GenRM", "nemotron", "general-prm",
              "Generative RM ranking response_1/response_2 (1-6)."),
    ModelSpec("ToolACE-8B", "Team-ACE/ToolACE-8B", "toolace", "specialized-prm",
              "Tool-use LLM used as an A/B selector."),
    ModelSpec("xLAM-7b-r", "Salesforce/xLAM-7b-r", "xlam", "specialized-prm",
              "Tool-use LLM used as an A/B selector."),
    ModelSpec("Qwen3-Coder", "Qwen/Qwen3-Coder-Next", "llm_judge", "llm-judge",
              "General chat LLM used as a pairwise judge."),
]

ALL_MODELS: List[ModelSpec] = TOOLPRM_MODELS + BASELINE_MODELS
REGISTRY: Dict[str, ModelSpec] = {m.key: m for m in ALL_MODELS}


def get(key: str) -> ModelSpec:
    if key not in REGISTRY:
        raise KeyError(f"Unknown model key '{key}'. Known: {sorted(REGISTRY)}")
    return REGISTRY[key]
