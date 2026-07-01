"""Text-generation backends for API and vLLM-served models.

This module is used by the generative evaluators (``toolprm``, ``toolprm_cot``
and any hosted-LLM judge). It deliberately contains **no credentials**: every
provider reads its key from an environment variable. Set whichever you need
before running, e.g.::

    export OPENAI_API_KEY=...
    export ANTHROPIC_API_KEY=...
    export GEMINI_API_KEY=...
    export TOGETHER_API_KEY=...
    # For a locally served (vLLM) model exposing an OpenAI-compatible endpoint:
    export TOOLPRM_BASE_URL=http://localhost:8001/v1
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional

DEBUG = int(os.environ.get("DEBUG", "0"))
_RETRY_BACKOFF = [1, 2, 4, 8, 16, 32]


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Environment variable {name} is not set. Export it before running "
            f"an evaluation that uses this provider."
        )
    return value


def generate_openai(model: str, messages: List[Dict], temperature: float = 0.0, **_) -> Optional[str]:
    import openai

    client = openai.OpenAI(api_key=_require_env("OPENAI_API_KEY"))
    output = None
    for sleep_time in _RETRY_BACKOFF:
        try:
            completion = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature
            )
            output = completion.choices[0].message.content
            break
        except Exception as exc:  # noqa: BLE001
            if DEBUG:
                print(f"[openai] retry in {sleep_time}s: {exc}")
            time.sleep(sleep_time)
    return output.strip() if output else output


def generate_claude(
    messages, model: str = "claude-sonnet-4-5-20250929", temperature: float = 0.0, max_tokens: int = 4096
) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=_require_env("ANTHROPIC_API_KEY"))
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    output = client.messages.create(
        model=model, temperature=temperature, max_tokens=max_tokens, messages=messages
    )
    return output.content[0].text.strip()


def generate_gemini(model: str, messages, temperature: float = 0.0, **_) -> Optional[str]:
    import google.generativeai as genai

    try:
        genai.configure(api_key=_require_env("GEMINI_API_KEY"))
        gen_model = genai.GenerativeModel(model)
        response = gen_model.generate_content(messages)
        return response.text.strip()
    except Exception as exc:  # noqa: BLE001
        if DEBUG:
            print(f"[gemini] error: {exc}")
        return None


def generate_together(model: str, messages: List[Dict], temperature: float = 0.0, **_) -> Optional[str]:
    import requests

    api_key = _require_env("TOGETHER_API_KEY")
    output = None
    for sleep_time in _RETRY_BACKOFF:
        try:
            res = requests.post(
                "https://api.together.xyz/v1/chat/completions",
                json={
                    "model": model,
                    "temperature": temperature if temperature > 1e-4 else 0,
                    "messages": messages,
                },
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=120,
            )
            data = res.json()
            if "error" in data:
                if data["error"].get("type") == "invalid_request_error":
                    return None
                raise RuntimeError(data["error"])
            output = data["choices"][0]["message"]["content"].strip()
            break
        except Exception as exc:  # noqa: BLE001
            if DEBUG:
                print(f"[together] retry in {sleep_time}s: {exc}")
            time.sleep(sleep_time)
    return output


def generate_vllm(messages: List[Dict], model: str, base_url: Optional[str] = None, **_) -> str:
    """Call a locally served, OpenAI-compatible vLLM endpoint.

    ``base_url`` defaults to ``$TOOLPRM_BASE_URL`` (falling back to the legacy
    ``$base_url``). The API key is irrelevant for a local server.
    """
    import openai

    base_url = base_url or os.environ.get("TOOLPRM_BASE_URL") or os.environ.get("base_url")
    if not base_url:
        raise RuntimeError(
            "No vLLM endpoint configured. Export TOOLPRM_BASE_URL "
            "(e.g. http://localhost:8001/v1)."
        )
    client = openai.OpenAI(api_key="EMPTY", base_url=base_url)
    completion = client.chat.completions.create(model=model, messages=messages)
    return completion.choices[0].message.content.strip()


# Routing by model-name heuristics. Hosted APIs are matched by substring; any
# other id (an HF path or a vLLM-served checkpoint) goes through the local
# OpenAI-compatible endpoint.
def get_generate_fn(model: str) -> Callable:
    name = model.lower()
    if "claude" in name:
        return lambda model, messages, **kw: generate_claude(messages=messages, model=model, **kw)
    if "gpt" in name:
        return generate_openai
    if "gemini" in name:
        return generate_gemini
    return lambda model, messages, **kw: generate_vllm(messages=messages, model=model, **kw)
