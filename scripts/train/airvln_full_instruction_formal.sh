#!/usr/bin/env bash
# Fresh LoRA baseline using an audited snapshot of existing collected data.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
if [[ "${TRAIN_MODE:-lora}" != "lora" ]]; then
    echo "Formal AirVLN baseline uses TRAIN_MODE=lora" >&2; exit 1
fi
export TRAIN_BUDGET_MODE="${TRAIN_BUDGET_MODE:-epochs}"
case "${TRAIN_BUDGET_MODE}" in
    epochs)
        if [[ "${MAX_STEPS:--1}" != "-1" ]]; then
            echo "Complete epochs require MAX_STEPS=-1; use TRAIN_BUDGET_MODE=steps for an explicit step budget" >&2
            exit 1
        fi
        export MAX_STEPS=-1
        ;;
    steps)
        export MAX_STEPS="${MAX_STEPS:-10000}"
        if [[ ! "${MAX_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
            echo "TRAIN_BUDGET_MODE=steps requires a positive integer MAX_STEPS" >&2; exit 1
        fi
        ;;
    *) echo "TRAIN_BUDGET_MODE must be epochs or steps" >&2; exit 1 ;;
esac
export WARMUP_STEPS="${WARMUP_STEPS:-200}"
export WARMUP_RATIO="${WARMUP_RATIO:-0}"
if [[ ! "${WARMUP_STEPS}" =~ ^(0|[1-9][0-9]*)$ ]] ||
   [[ "${TRAIN_BUDGET_MODE}" == steps && "${WARMUP_STEPS}" -ge "${MAX_STEPS}" ]]; then
    echo "WARMUP_STEPS must be a nonnegative integer smaller than the step budget" >&2; exit 1
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-1,2,3}"
PREPARED_ROOT="${AIRVLN_PREPARED_ROOT:-${ROOT}/data/airvln/full_instruction}"
export AIRVLN_TRAIN_MANIFEST="${AIRVLN_TRAIN_MANIFEST:-${PREPARED_ROOT}/train.json}"
export AIRVLN_DEV_MANIFEST="${AIRVLN_DEV_MANIFEST:-${PREPARED_ROOT}/dev.json}"
export AIRVLN_REQUIRE_COMPLETE_DATA=0
export AIRVLN_REQUIRE_COLLECTED_DATA=1
export AIRVLN_FORMAL_TRAINING=1
export TRAIN_MODE=lora
export NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
export MODEL_PATH="${MODEL_PATH:-/mnt/sdc/weiguanzhao/navila-llama3-8b-8f}"
export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/checkpoints/navila-airvln-collected-lora-optimized}"
export NONFINITE_CHECK_MODE="${NONFINITE_CHECK_MODE:-step}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
export SAVE_STEPS="${SAVE_STEPS:-1000}"
export EVAL_STEPS="${EVAL_STEPS:-1000}"
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-0}"
exec bash "${SCRIPT_DIR}/airvln_full_instruction.sh" "$@"
