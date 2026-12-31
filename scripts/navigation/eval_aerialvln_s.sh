#!/usr/bin/env bash
# Evaluate the AerialVLN-S full-instruction baseline on physical GPU 2.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT}"

export CUDA_VISIBLE_DEVICES="${AERIALVLN_S_EVAL_GPU:-2}"
export NAVILA_EVAL_DEVICE=cuda:0
export NAVILA_MODEL_PATH="${AERIALVLN_S_EVAL_CHECKPOINT:-${ROOT}/checkpoints/navila-airvln-s-full-lora/checkpoint-92000}"
export AIRVLN_SPLIT="${AIRVLN_SPLIT:-val_seen}"

echo "AerialVLN-S evaluation: physical GPU ${CUDA_VISIBLE_DEVICES}, model device ${NAVILA_EVAL_DEVICE}"
ARGS=(--dataset aerialvln-s --instruction-mode full --history-mode recent --max-steps "${AIRVLN_MAX_STEPS:-500}")
exec bash "${SCRIPT_DIR}/eval_airvln_7600.sh" "${ARGS[@]}" "$@"
