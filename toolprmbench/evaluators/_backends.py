"""Model-loading / generation backends shared by the local evaluators.

Heavy dependencies (``torch``, ``transformers``, ``vllm``) are imported lazily
so that importing an evaluator module - or the package as a whole - does not
require a GPU stack to be installed.
"""

from __future__ import annotations

from typing import List, Dict, Tuple


# --------------------------------------------------------------------------- #
# Hugging Face transformers (greedy decoding over a chat template)
# --------------------------------------------------------------------------- #
def load_hf_chat(model_id: str, trust_remote_code: bool = False) -> Tuple:
    import torch  # noqa: F401  (ensures a clear error if torch is missing)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype="auto", device_map="auto", trust_remote_code=trust_remote_code
    )
    model.eval()
    return model, tokenizer


def hf_chat_generate(model, tokenizer, messages: List[Dict], max_new_tokens: int = 4096) -> str:
    import torch

    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)


# --------------------------------------------------------------------------- #
# vLLM (offline ``LLM.chat``)
# --------------------------------------------------------------------------- #
def load_vllm(model_id: str, **kwargs):
    from vllm import LLM

    return LLM(model=model_id, **kwargs)


def vllm_chat_generate(llm, messages: List[Dict], max_new_tokens: int = 8192,
                       temperature: float = 0.0, top_p: float = 1.0) -> str:
    from vllm import SamplingParams

    params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens)
    outputs = llm.chat(messages, sampling_params=params)
    return outputs[0].outputs[0].text
