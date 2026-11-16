#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export NAVILA_EVAL_DEVICE="${NAVILA_EVAL_DEVICE:-cuda:0}"
export SUBGOAL_COMPLETION_DEVICE="${SUBGOAL_COMPLETION_DEVICE:-cpu}"
export SUBGOAL_SIGLIP_DEVICE="${SUBGOAL_SIGLIP_DEVICE:-cpu}"
export IGKS_DEVICE="${IGKS_DEVICE:-cpu}"
LOG_DIR="${AIRVLN_CONSOLE_LOG_DIR:-${REPO_ROOT}/logs/airvln/console}"
CHECKPOINT="${NAVILA_MODEL_PATH:-${REPO_ROOT}/checkpoints/navila-openfly-action-head-offline-fp32-restart/checkpoint-7600}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/eval-$(basename -- "${CHECKPOINT}")-$(date '+%Y%m%d-%H%M%S')-$$.log"
echo "Console log: ${LOG_FILE}"
python scripts/navigation/eval_airvln.py \
    --workspace "${AIRVLN_WORKSPACE:-/mnt/sdd/weiguanzhao/AirVLN_ws}" \
    --checkpoint "${CHECKPOINT}" \
    --completion-checkpoint "${SUBGOAL_COMPLETION_CHECKPOINT:-${REPO_ROOT}/checkpoints/subgoal_completion/best.pt}" \
    --split "${AIRVLN_SPLIT:-val_unseen}" \
    --port "${AIRVLN_SIM_PORT:-31000}" "$@" 2>&1 | tee "${LOG_FILE}"
