#!/usr/bin/env bash
# Evaluate the general / specialized reward-model baselines that run locally
# (HF transformers or offline vLLM). Each model is scored on all four datasets.
#
# Usage:
#   bash scripts/run_specialized_prms.sh                 # run every baseline
#   MODELS="RM-R1 RRM-7B" bash scripts/run_specialized_prms.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
DATASETS=(GTA tooltalk bfcl ToolSandbox)

# model-key -> handled by toolprmbench.models registry
MODELS=${MODELS:-"Skywork-PRM RM-R1 RRM-7B Nemotron-GenRM ToolACE-8B xLAM-7b-r Qwen3-Coder"}

for MODEL_KEY in ${MODELS}; do
  for DATASET in "${DATASETS[@]}"; do
    echo "==================== ${MODEL_KEY} | ${DATASET} ===================="
    python -m toolprmbench.evaluate --model-key "${MODEL_KEY}" --dataset "${DATASET}"
  done
done
