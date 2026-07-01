#!/usr/bin/env bash
# Evaluate the tool-using specialized PRMs (ToolPRM family). Each model is served
# behind an OpenAI-compatible vLLM endpoint, then queried over all four datasets.
#
# Model weights: https://huggingface.co/wjldw
#   wjldw/ToolPRM-Base-v4        -> evaluator: toolprm
#   wjldw/ToolPRM-GRPO-v4        -> evaluator: toolprm
#   wjldw/ToolPRM-GRPO-synthesis -> evaluator: toolprm
#   wjldw/ToolPRM-CoT-v4         -> evaluator: toolprm_cot
#
# Usage:
#   bash scripts/run_toolprm.sh
#   MODELS="ToolPRM-Base-v4 ToolPRM-CoT-v4" bash scripts/run_toolprm.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export TORCHDYNAMO_DISABLE=1
GPU=${GPU:-0,1}
PORT=${PORT:-8001}
TP_SIZE=${TP_SIZE:-2}
export CUDA_VISIBLE_DEVICES=${GPU}
export TOOLPRM_BASE_URL="http://localhost:${PORT}/v1"

DATASETS=(GTA tooltalk bfcl ToolSandbox)
MODELS=${MODELS:-"ToolPRM-Base-v4 ToolPRM-GRPO-v4 ToolPRM-GRPO-synthesis ToolPRM-CoT-v4"}

# Map registry key -> Hugging Face id and evaluator.
declare -A HF_ID=(
  ["ToolPRM-Base-v4"]="wjldw/ToolPRM-Base-v4"
  ["ToolPRM-GRPO-v4"]="wjldw/ToolPRM-GRPO-v4"
  ["ToolPRM-GRPO-synthesis"]="wjldw/ToolPRM-GRPO-synthesis"
  ["ToolPRM-CoT-v4"]="wjldw/ToolPRM-CoT-v4"
)
declare -A EVALUATOR=(
  ["ToolPRM-Base-v4"]="toolprm"
  ["ToolPRM-GRPO-v4"]="toolprm"
  ["ToolPRM-GRPO-synthesis"]="toolprm"
  ["ToolPRM-CoT-v4"]="toolprm_cot"
)

for MODEL_KEY in ${MODELS}; do
  MODEL_ID=${HF_ID[$MODEL_KEY]}
  echo "==================== Serving ${MODEL_KEY} (${MODEL_ID}) ===================="
  python -m vllm.entrypoints.openai.api_server \
      --model "${MODEL_ID}" \
      --tensor-parallel-size "${TP_SIZE}" \
      --port "${PORT}" \
      --max-model-len 16384 \
      --trust-remote-code &
  SERVER_PID=$!

  # Wait for the endpoint to become healthy.
  echo "Waiting for vLLM endpoint at ${TOOLPRM_BASE_URL} ..."
  until curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; do
    sleep 5
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "vLLM server exited unexpectedly." >&2
      exit 1
    fi
  done

  for DATASET in "${DATASETS[@]}"; do
    echo "-------------------- ${MODEL_KEY} | ${DATASET} --------------------"
    python -m toolprmbench.evaluate \
        --evaluator "${EVALUATOR[$MODEL_KEY]}" \
        --model "${MODEL_ID}" \
        --dataset "${DATASET}" \
        --proc_num 8
  done

  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
  echo "Stopped vLLM for ${MODEL_KEY}"
done

echo "All ToolPRM runs completed."
