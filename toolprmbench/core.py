"""Shared building blocks for every ToolPRMBench evaluator.

Each evaluation script under :mod:`toolprmbench.evaluators` is responsible only
for the model-specific bits (how to render the prompt, how to load the model,
how to parse the answer). Everything that is common across evaluators lives
here so the per-model scripts stay short and consistent:

* dataset loading / result serialization
* position-bias-free ordering of the two candidate actions
* JSON sanitisation and lenient dict extraction
* the evaluation loop and accuracy reporting
"""

from __future__ import annotations

import ast
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:  # tqdm is optional at import time so unit tests can run without it
    from tqdm import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is unavailable
    def tqdm(iterable, **_kwargs):
        return iterable


DATASETS = ["GTA", "tooltalk", "bfcl", "ToolSandbox"]

# Resolve default data / results locations relative to the repository root so the
# scripts work regardless of the current working directory, while still allowing
# an override through environment variables.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.environ.get("TOOLPRMBENCH_DATA_DIR", os.path.join(_REPO_ROOT, "data"))
DEFAULT_RESULTS_DIR = os.environ.get("TOOLPRMBENCH_RESULTS_DIR", os.path.join(_REPO_ROOT, "results"))

# A fixed seed keeps the random A/B ordering reproducible across runs.
DEFAULT_SEED = 42


# --------------------------------------------------------------------------- #
# Dataset / result IO
# --------------------------------------------------------------------------- #
def load_eval_set(dataset: str, data_dir: str = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    """Load ``prmbench_<dataset>.json`` from ``data_dir``."""
    path = os.path.join(data_dir, f"prmbench_{dataset}.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def model_tag(model: str) -> str:
    """Turn a model id / local path into a filesystem-friendly tag.

    Hugging Face ids (``org/name``) keep their last component; local snapshot
    paths under an HF cache keep the ``models--org--name`` directory name.
    """
    model = model.rstrip("/")
    if "/" not in model:
        return model
    parts = [p for p in model.split("/") if p]
    for part in reversed(parts):
        if part.startswith("models--"):
            return part.replace("models--", "").replace("--", "_")
    return parts[-1]


def save_results(
    results: Sequence[Dict[str, Any]],
    model: str,
    dataset: str,
    results_dir: str = DEFAULT_RESULTS_DIR,
) -> str:
    """Serialize ``results`` to ``results_dir/prmbench_<dataset>_<model>.json``."""
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"prmbench_{dataset}_{model_tag(model)}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(sanitize_for_json(list(results)), fh, indent=2, ensure_ascii=False)
    return out_path


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def sanitize_for_json(obj: Any) -> Any:
    """Recursively coerce values that ``json.dump`` cannot serialize.

    Handles ``Ellipsis``, sets/tuples and (optionally) numpy scalars so PRM
    scoring outputs round-trip cleanly.
    """
    if obj is ...:
        return None
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(v) for v in obj]
    # Lazily handle numpy without making it a hard dependency.
    try:  # pragma: no cover - exercised only when numpy is installed
        import numpy as np

        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return [sanitize_for_json(v) for v in obj.tolist()]
    except Exception:
        pass
    return obj


def extract_dict(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """Best-effort extraction of the first JSON/dict object from ``text``.

    Tries a strict ``json.loads`` first, then falls back to a brace-balanced
    scan parsed with :func:`ast.literal_eval`, which tolerates the single
    quotes and stray prose that chat models often emit.
    """
    if not text:
        return None
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    in_string: Optional[str] = None
    escape = False
    brace_balance = 0
    start = -1
    for i, c in enumerate(text):
        if in_string is None:
            if c == "{":
                if brace_balance == 0:
                    start = i
                brace_balance += 1
            elif c == "}":
                if brace_balance > 0:
                    brace_balance -= 1
                    if brace_balance == 0 and start != -1:
                        candidate = text[start : i + 1].replace("\\", "\\\\")
                        try:
                            parsed = ast.literal_eval(candidate)
                            if isinstance(parsed, dict):
                                return parsed
                        except (SyntaxError, ValueError):
                            pass
                        start = -1
            elif c in ("\"", "'") and not escape:
                in_string = c
        else:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == in_string:
                in_string = None
        if c != "\\":
            escape = False
    return None


# --------------------------------------------------------------------------- #
# Prompt-construction helpers
# --------------------------------------------------------------------------- #
def to_text(value: Any) -> str:
    """Return a string for an action/field, JSON-encoding non-strings."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def format_history(history: Any) -> str:
    """Render a chat history list as ``role: content`` lines."""
    if not isinstance(history, list):
        return str(history)
    parts = []
    for m in history:
        if isinstance(m, dict):
            role = m.get("role", "")
            content = m.get("content", "")
            if isinstance(content, list):
                content = json.dumps(content, ensure_ascii=False)
            parts.append(f"{role}: {content}")
        else:
            parts.append(str(m))
    return "\n".join(parts)


def tool_summaries(functions: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Condense raw ``functions`` metadata into ``name/description/parameters``."""
    if not functions:
        return []
    summaries = []
    for f in functions:
        api_names = f.get("api_names") or ["unknown"]
        summaries.append(
            {
                "name": api_names[-1],
                "description": f.get("description", ""),
                "parameters": f.get("parameters", {}),
            }
        )
    return summaries


def assign_order(
    chosen: Any,
    rejected: Any,
    label_a: str,
    label_b: str,
    rng: random.Random,
) -> Tuple[str, str, str]:
    """Randomly place chosen/rejected into slot A/B to avoid position bias.

    Returns ``(slot_a_text, slot_b_text, ground_truth_label)`` where the ground
    truth label is whichever slot holds the *chosen* action.
    """
    chosen_str, rejected_str = to_text(chosen), to_text(rejected)
    if rng.random() < 0.5:
        return chosen_str, rejected_str, label_a
    return rejected_str, chosen_str, label_b


# --------------------------------------------------------------------------- #
# Evaluation driver
# --------------------------------------------------------------------------- #
@dataclass
class EvalConfig:
    """Common command-line configuration shared by every evaluator."""

    model: str
    dataset: str
    data_dir: str = DEFAULT_DATA_DIR
    results_dir: str = DEFAULT_RESULTS_DIR
    seed: int = DEFAULT_SEED
    limit: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def run_evaluation(
    config: EvalConfig,
    process_item: Callable[[Dict[str, Any]], Dict[str, Any]],
    retries: int = 0,
) -> List[Dict[str, Any]]:
    """Iterate the dataset, applying ``process_item`` to each example.

    ``process_item`` must annotate and return the example with at least a
    ``correct`` field (1/0). On exception, the item is retried ``retries`` times
    and otherwise recorded as incorrect so a single bad example never aborts a
    full run. Accuracy is printed and the annotated results are saved to disk.
    """
    eval_set = load_eval_set(config.dataset, config.data_dir)
    if config.limit is not None:
        eval_set = eval_set[: config.limit]

    results: List[Dict[str, Any]] = []
    for item in tqdm(eval_set, desc=f"{config.dataset}"):
        result = None
        for attempt in range(retries + 1):
            try:
                result = process_item(item)
                break
            except Exception as exc:  # noqa: BLE001 - keep the run alive
                print(f"[warn] item failed (attempt {attempt + 1}): {exc}")
        if result is None:
            item["correct"] = 0
            result = item
        results.append(result)

    report(results, config)
    save_results(results, config.model, config.dataset, config.results_dir)
    return results


def run_evaluation_concurrent(
    config: EvalConfig,
    process_item: Callable[[Dict[str, Any]], Dict[str, Any]],
    workers: int = 8,
) -> List[Dict[str, Any]]:
    """Like :func:`run_evaluation` but fans items out across a thread pool.

    Intended for I/O-bound evaluators that call a hosted API or a locally
    served (vLLM) model over HTTP. Output order matches the dataset order.
    """
    from concurrent.futures import ThreadPoolExecutor

    eval_set = load_eval_set(config.dataset, config.data_dir)
    if config.limit is not None:
        eval_set = eval_set[: config.limit]

    def safe(item):
        try:
            return process_item(item)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] item failed: {exc}")
            item["correct"] = 0
            return item

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(tqdm(pool.map(safe, eval_set), total=len(eval_set), desc=config.dataset))

    report(results, config)
    save_results(results, config.model, config.dataset, config.results_dir)
    return results


def accuracy(results: Sequence[Dict[str, Any]]) -> float:
    scored = [r for r in results if r is not None and "correct" in r]
    if not scored:
        return 0.0
    return sum(int(r["correct"]) for r in scored) / len(scored)


def report(results: Sequence[Dict[str, Any]], config: EvalConfig) -> None:
    scored = [r for r in results if r is not None and "correct" in r]
    correct = sum(int(r["correct"]) for r in scored)
    total = len(scored)
    acc = correct / total if total else 0.0
    print(f"Model:    {config.model}")
    print(f"Dataset:  {config.dataset}")
    print(f"Accuracy: {acc:.4f}  ({correct}/{total})")
