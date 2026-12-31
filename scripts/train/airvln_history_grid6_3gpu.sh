#!/usr/bin/env bash
# Full collected-data LoRA training, warm-started with spatially pooled history.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${HISTORY_OUTPUT_GRID_SIZE:-6}" != "6" ]]; then
    echo "This profile requires HISTORY_OUTPUT_GRID_SIZE=6; use the generic launcher for other grids" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-1,2,3}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-3}"
export MODEL_PATH="${MODEL_PATH:-/mnt/sdb/weiguanzhao/navila-airvln-collected-lora-fresh/checkpoint-32000}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/sdb/weiguanzhao/navila-airvln-history-grid6-lora}"
export HISTORY_OUTPUT_GRID_SIZE=6
export TRAIN_BUDGET_MODE="${TRAIN_BUDGET_MODE:-epochs}"
export NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
export LEARNING_RATE="${LEARNING_RATE:-1e-5}"
export WARMUP_STEPS="${WARMUP_STEPS:-200}"
export WARMUP_RATIO="${WARMUP_RATIO:-0}"
export SAVE_STEPS="${SAVE_STEPS:-1000}"
export EVAL_STEPS="${EVAL_STEPS:-1000}"
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-0}"
exec bash "${SCRIPT_DIR}/airvln_full_instruction_formal.sh" "$@"
