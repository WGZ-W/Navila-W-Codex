#!/usr/bin/env bash
# Train the native eight-action full-instruction baseline on collected AerialVLN-S data.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT}"

export AIRVLN_DATASET=aerialvln-s
export AIRVLN_PREPARED_ROOT="${AIRVLN_PREPARED_ROOT:-/mnt/sdb/weiguanzhao/airvln-data/aerialvln-s/full_instruction}"
export AIRVLN_TRAIN_MANIFEST="${AIRVLN_TRAIN_MANIFEST:-${AIRVLN_PREPARED_ROOT}/train.json}"
export AIRVLN_DEV_MANIFEST="${AIRVLN_DEV_MANIFEST:-${AIRVLN_PREPARED_ROOT}/dev.json}"
export OUTPUT_DIR="${AERIALVLN_S_OUTPUT_DIR:-${ROOT}/checkpoints/navila-airvln-s-full-lora}"
export HISTORY_OUTPUT_GRID_SIZE="${HISTORY_OUTPUT_GRID_SIZE:-6}"

# Derive the DDP worker count from the validated CUDA_VISIBLE_DEVICES list.
unset GPUS_PER_NODE

if [[ ! -s "${AIRVLN_TRAIN_MANIFEST}" || ! -s "${AIRVLN_DEV_MANIFEST}" ]]; then
    printf 'Missing AerialVLN-S train/dev manifests: %s, %s\n' "${AIRVLN_TRAIN_MANIFEST}" "${AIRVLN_DEV_MANIFEST}" >&2
    printf 'Prepare the collected data with:\nAIRVLN_DATASET=aerialvln-s AIRVLN_PREPARED_ROOT=%q bash scripts/navigation/prepare_airvln_full_training.sh\n' "${AIRVLN_PREPARED_ROOT}" >&2
    exit 1
fi

# Check the destination filesystem before the training launcher creates logs.
# The standard LoRA checkpoint needs space for model and optimizer staging.
MIN_FREE_GIB="${AERIALVLN_S_MIN_FREE_GIB:-2}"
if [[ ! "${MIN_FREE_GIB}" =~ ^[1-9][0-9]*$ ]]; then
    echo "AERIALVLN_S_MIN_FREE_GIB must be a positive integer." >&2
    exit 1
fi
SPACE_PATH="${OUTPUT_DIR}"
while [[ ! -d "${SPACE_PATH}" ]]; do
    SPACE_PATH="$(dirname -- "${SPACE_PATH}")"
done
FREE_KIB="$(LC_ALL=C df -Pk -- "${SPACE_PATH}" | awk 'NR == 2 {print $4}')"
if [[ ! "${FREE_KIB}" =~ ^[0-9]+$ ]]; then
    printf 'Could not determine available space for %s\n' "${OUTPUT_DIR}" >&2
    exit 1
fi
if (( FREE_KIB < MIN_FREE_GIB * 1024 * 1024 )); then
    printf 'Insufficient checkpoint space for %s. Available: %d MiB.\n' "${OUTPUT_DIR}" "$(( FREE_KIB / 1024 ))" >&2
    printf 'Free at least %s GiB on the output filesystem before launching.\n' "${MIN_FREE_GIB}" >&2
    exit 1
fi

exec bash "${SCRIPT_DIR}/airvln_full_instruction_formal.sh" "$@"
