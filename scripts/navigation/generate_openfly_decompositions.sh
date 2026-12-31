#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
MANIFEST="${OPENFLY_DECOMPOSITION_MANIFEST:-/mnt/sdc/weiguanzhao/Navila-W-Journal/data/vln_history_manifest.jsonl}"
DATA_ROOT="${OPENFLY_RLDS_ROOT:-/mnt/sdc/weiguanzhao/OpenFly-rlds-my}"
DATASET_INFO="${OPENFLY_RLDS_DATASET_INFO:-${DATA_ROOT}/vln_history/1.0.0/dataset_info.json}"
OUTPUT="${OPENFLY_DECOMPOSITION_OUTPUT:-${ROOT}/data/decompositions/openfly/vln_history_v2}"
MODEL="${QWEN_MODEL_PATH:-/mnt/sdc/weiguanzhao/Qwen3-8B}"
PYTHON="${QWEN_PYTHON:-/mnt/sdc/weiguanzhao/miniconda3/envs/qwen3-decompose/bin/python}"
GPU_IDS="${QWEN_GPUS:-0,1,2,3}"
LOG_ROOT="${OPENFLY_DECOMPOSITION_LOG_ROOT:-${ROOT}/logs/openfly/decomposition}"

if [[ ! -r "${MANIFEST}" || ! -r "${DATASET_INFO}" || ! -r "${MODEL}/config.json" ]]; then
    echo "Check the OpenFly manifest, RLDS dataset_info.json, and local Qwen model paths." >&2
    exit 2
fi
if ! command -v "${PYTHON}" >/dev/null; then
    echo "Set QWEN_PYTHON to Python from a Qwen3 environment." >&2
    exit 2
fi
if ! [[ "${GPU_IDS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "QWEN_GPUS must contain a comma-separated list of GPU indices." >&2
    exit 2
fi
IFS=',' read -r -a GPUS <<< "${GPU_IDS}"

mkdir -p "${OUTPUT}" "${LOG_ROOT}"
exec 9>"${OUTPUT}/.build.lock"
if ! flock -n 9; then
    echo "An OpenFly decomposition run already owns ${OUTPUT}" >&2
    exit 1
fi
LOG_DIR="$(mktemp -d "${LOG_ROOT}/openfly-v2-XXXXXXXX")"
echo "Output: ${OUTPUT}"
echo "Worker logs: ${LOG_DIR}"

ARGS=(
    scripts/navigation/generate_openfly_decompositions.py
    --manifest "${MANIFEST}" --dataset-info "${DATASET_INFO}" --output-root "${OUTPUT}" --model-path "${MODEL}"
    --batch-size "${QWEN_BATCH_SIZE:-4}" --max-new-tokens "${QWEN_MAX_NEW_TOKENS:-4096}"
    --max-attempts "${QWEN_MAX_ATTEMPTS:-3}"
)
PIDS=()
for worker in "${!GPUS[@]}"; do
    WORKER_ARGS=("${ARGS[@]}" --num-workers "${#GPUS[@]}" --worker-index "${worker}")
    WORKER_LOG="${LOG_DIR}/worker-${worker}.log"
    CUDA_VISIBLE_DEVICES="${GPUS[worker]}" "${PYTHON}" -u "${WORKER_ARGS[@]}" >"${WORKER_LOG}" 2>&1 &
    PIDS+=("$!")
done

status=0
for worker in "${!PIDS[@]}"; do
    if ! wait "${PIDS[worker]}"; then
        echo "Worker ${worker} failed. See ${LOG_DIR}/worker-${worker}.log." >&2
        status=1
    fi
done
if ! CUDA_VISIBLE_DEVICES="" "${PYTHON}" "${ARGS[@]}" --check-only; then
    status=1
fi
echo "Coverage report: ${OUTPUT}/coverage.json"
exit "${status}"
