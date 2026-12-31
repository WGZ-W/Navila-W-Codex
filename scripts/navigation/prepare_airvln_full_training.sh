#!/usr/bin/env bash
# Export all valid already-collected data; no simulator or full-coverage requirement.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
WORKSPACE="${AIRVLN_WORKSPACE:-/mnt/sdd/weiguanzhao/AirVLN_ws}"
DATASET="${AIRVLN_DATASET:-aerialvln}"
case "${DATASET}" in
    aerialvln)
        DEFAULT_PREPARED_ROOT="${ROOT}/data/airvln/full_instruction"
        DEFAULT_EPISODE_ROOT="${WORKSPACE}/DATA/img_features/collect/AerialVLN"
        ;;
    aerialvln-s)
        DEFAULT_PREPARED_ROOT="${ROOT}/data/airvln/aerialvln_s_full_instruction"
        DEFAULT_EPISODE_ROOT="${WORKSPACE}/DATA/img_features/episode_cache/aerialvln-s"
        ;;
    *) echo "AIRVLN_DATASET must be aerialvln or aerialvln-s" >&2; exit 1 ;;
esac
PREPARED_ROOT="${AIRVLN_PREPARED_ROOT:-${DEFAULT_PREPARED_ROOT}}"
EPISODE_ROOT="${AIRVLN_EPISODE_CACHE_ROOT:-${DEFAULT_EPISODE_ROOT}}"
LOG_DIR="${AIRVLN_PREPARE_LOG_DIR:-${ROOT}/logs/airvln/prepare}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${DATASET}-full-training-$(date '+%Y%m%d-%H%M%S')-$$.log"
{
echo "Prepare available collected ${DATASET} train data: ${PREPARED_ROOT}"
echo "Trusted episode archives: ${EPISODE_ROOT}"
echo "Preparation log: ${LOG_FILE}"
CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 python -u scripts/navigation/prepare_airvln_training.py \
    --workspace "${WORKSPACE}" --dataset "${DATASET}" --episode-cache-root "${EPISODE_ROOT}" \
    --output "${PREPARED_ROOT}" --collected-only --allow-partial "$@"
} 2>&1 | tee "${LOG_FILE}"
