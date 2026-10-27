#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

DATA_ROOT="${OPENFLY_RLDS_ROOT:-/mnt/sdc/weiguanzhao/OpenFly-rlds-my}"
DECOMPOSITION_ROOT="${TRAIN_DECOMPOSITION_ROOT:-/mnt/sdc/weiguanzhao/Navila-W-Journal/data/decompositions/vln_history}"
SIGLIP_MODEL_PATH="${SUBGOAL_SIGLIP_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224}"
OUTPUT="${SUBGOAL_COMPLETION_DATA:-${REPO_ROOT}/data/subgoal_completion/train.jsonl}"
SPLIT="${SUBGOAL_COMPLETION_SPLIT:-train}"
POSITIVE_WINDOW="${SUBGOAL_POSITIVE_WINDOW:-2}"
NUM_WORKERS="${SUBGOAL_BUILD_WORKERS:-4}"
GPU_IDS="${SUBGOAL_BUILD_GPUS:-0,1,2,3}"
ANNOTATIONS="${SUBGOAL_ALIGNMENT_ANNOTATIONS:-}"
SKIP_MISSING="${SUBGOAL_SKIP_MISSING:-0}"

if ! [[ "${NUM_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "SUBGOAL_BUILD_WORKERS must be a positive integer" >&2
    exit 2
fi

IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
if (( ${#GPU_ARRAY[@]} < NUM_WORKERS )); then
    echo "SUBGOAL_BUILD_GPUS must provide at least ${NUM_WORKERS} comma-separated GPU IDs" >&2
    exit 2
fi

if [[ ! -d "${DATA_ROOT}/vln_history" ]]; then
    echo "RLDS dataset not found under ${DATA_ROOT}/vln_history" >&2
    exit 1
fi
if [[ ! -d "${DECOMPOSITION_ROOT}" ]]; then
    echo "Training decomposition directory not found: ${DECOMPOSITION_ROOT}" >&2
    exit 1
fi
if [[ ! -d "${SIGLIP_MODEL_PATH}" ]]; then
    echo "SigLIP model directory not found: ${SIGLIP_MODEL_PATH}" >&2
    exit 1
fi
if [[ -n "${ANNOTATIONS}" && ! -f "${ANNOTATIONS}" ]]; then
    echo "Subgoal alignment annotations not found: ${ANNOTATIONS}" >&2
    exit 1
fi

mkdir -p "$(dirname -- "${OUTPUT}")"

declare -a PIDS=()
declare -a PARTS=()

for ((worker = 0; worker < NUM_WORKERS; worker++)); do
    part="${OUTPUT%.jsonl}.part-${worker}.jsonl"
    log="${part}.log"
    PARTS+=("${part}")

    args=(
        python "${REPO_ROOT}/scripts/build_subgoal_completion_dataset.py"
        --data-root "${DATA_ROOT}"
        --decomposition-root "${DECOMPOSITION_ROOT}"
        --siglip-model-path "${SIGLIP_MODEL_PATH}"
        --output "${part}"
        --device cuda:0
        --split "${SPLIT}"
        --positive-window "${POSITIVE_WINDOW}"
        --num-workers "${NUM_WORKERS}"
        --worker-index "${worker}"
    )
    if [[ -n "${ANNOTATIONS}" ]]; then
        args+=(--annotations "${ANNOTATIONS}")
    fi
    if [[ "${SKIP_MISSING}" == "1" ]]; then
        args+=(--skip-missing)
    fi

    echo "Starting worker ${worker} on GPU ${GPU_ARRAY[worker]} (log: ${log})"
    CUDA_VISIBLE_DEVICES="${GPU_ARRAY[worker]}" "${args[@]}" >"${log}" 2>&1 &
    PIDS+=("$!")
done

status=0
for worker in "${!PIDS[@]}"; do
    if ! wait "${PIDS[worker]}"; then
        echo "Worker ${worker} failed; inspect ${PARTS[worker]}.log" >&2
        status=1
    fi
done
if (( status != 0 )); then
    exit "${status}"
fi

cat -- "${PARTS[@]}" >"${OUTPUT}"

echo "Combined ${NUM_WORKERS} shards into ${OUTPUT}"
wc -l "${OUTPUT}"
echo "Positive examples: $(grep -c '"label": 1' "${OUTPUT}" || true)"
echo "Negative examples: $(grep -c '"label": 0' "${OUTPUT}" || true)"

