#!/usr/bin/env bash
# Fresh LoRA profile for physical GPUs 1,2,3 on the four-GPU machine.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-1,2,3}"
if [[ ! "${CUDA_VISIBLE_DEVICES}" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]]; then
    echo "This profile requires three distinct GPU indices, e.g. CUDA_VISIBLE_DEVICES=1,2,3" >&2
    exit 1
fi
IFS=',' read -r -a SELECTED_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
if [[ "${SELECTED_GPU_IDS[0]}" == "${SELECTED_GPU_IDS[1]}" ||
      "${SELECTED_GPU_IDS[0]}" == "${SELECTED_GPU_IDS[2]}" ||
      "${SELECTED_GPU_IDS[1]}" == "${SELECTED_GPU_IDS[2]}" ]]; then
    echo "CUDA_VISIBLE_DEVICES must contain three distinct GPU indices" >&2
    exit 1
fi
if [[ "${GPUS_PER_NODE:-3}" != "3" ]]; then
    echo "GPUS_PER_NODE must be 3 for this profile" >&2
    exit 1
fi
export GPUS_PER_NODE=3
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
# 3 * 1 * 21 = 63, the closest integer-accumulation batch to the previous 64.
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-21}"
export TRAIN_MODE="${TRAIN_MODE:-lora}"
export MODEL_PATH="${MODEL_PATH:-/mnt/sdc/weiguanzhao/navila-llama3-8b-8f}"
export OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/navila-openfly-action-head-offline-lora-gpu123-fresh}"
export ALLOW_AUTO_RESUME="${ALLOW_AUTO_RESUME:-0}"
export IGKS_MODE="${IGKS_MODE:-offline}"
export IGKS_DEVICE="${IGKS_DEVICE:-cpu}"
export IGKS_KEYFRAME_CACHE="${IGKS_KEYFRAME_CACHE:-/mnt/sdc/weiguanzhao/OpenFly-rlds-my/igks_train.jsonl}"
export OPENFLY_RLDS_SHUFFLE_BUFFER="${OPENFLY_RLDS_SHUFFLE_BUFFER:-512}"
export SAVE_STEPS="${SAVE_STEPS:-1000}"
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-0}"

exec bash "${SCRIPT_DIR}/openfly_action_head.sh" "$@"
