#!/usr/bin/env bash
# Export all valid already-collected data; no simulator or full-coverage requirement.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
WORKSPACE="${AIRVLN_WORKSPACE:-/mnt/sdd/weiguanzhao/AirVLN_ws}"
PREPARED_ROOT="${AIRVLN_PREPARED_ROOT:-${ROOT}/data/airvln/full_instruction}"
EPISODE_ROOT="${AIRVLN_EPISODE_CACHE_ROOT:-${WORKSPACE}/DATA/img_features/collect/AerialVLN}"
LOG_DIR="${AIRVLN_PREPARE_LOG_DIR:-${ROOT}/logs/airvln/prepare}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/full-training-$(date '+%Y%m%d-%H%M%S')-$$.log"
{
echo "Prepare available collected AirVLN train data: ${PREPARED_ROOT}"
echo "Trusted episode archives: ${EPISODE_ROOT}"
echo "Preparation log: ${LOG_FILE}"
CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 python -u scripts/navigation/prepare_airvln_training.py \
    --workspace "${WORKSPACE}" --episode-cache-root "${EPISODE_ROOT}" \
    --output "${PREPARED_ROOT}" --collected-only --allow-partial "$@"
} 2>&1 | tee "${LOG_FILE}"
