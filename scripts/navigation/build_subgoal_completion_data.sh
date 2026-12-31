#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

DATA_ROOT="${OPENFLY_RLDS_ROOT:-/mnt/sdc/weiguanzhao/OpenFly-rlds-my}"
DECOMPOSITION_ROOT="${TRAIN_DECOMPOSITION_ROOT:-/mnt/sdc/weiguanzhao/Navila-W-Journal/data/decompositions/vln_history}"
SIGLIP_MODEL_PATH="${SUBGOAL_SIGLIP_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224}"
ALIGNMENT_METHOD="${SUBGOAL_ALIGNMENT_METHOD:-auto}"
DEFAULT_OUTPUT="${REPO_ROOT}/data/subgoal_completion/train.jsonl"
if [[ "${ALIGNMENT_METHOD}" == "monotone_ot" ]]; then
    DEFAULT_OUTPUT="${REPO_ROOT}/data/subgoal_completion/train.monotone_ot.jsonl"
fi
OUTPUT="${SUBGOAL_COMPLETION_DATA:-${DEFAULT_OUTPUT}}"
SPLIT="${SUBGOAL_COMPLETION_SPLIT:-train}"
POSITIVE_WINDOW="${SUBGOAL_POSITIVE_WINDOW:-2}"
AUDIT_EPISODES="${SUBGOAL_ALIGNMENT_AUDIT_EPISODES:-32}"
NUM_WORKERS="${SUBGOAL_BUILD_WORKERS:-1}"
GPU_IDS="${SUBGOAL_BUILD_GPUS:-0,1,2,3}"
ANNOTATIONS="${SUBGOAL_ALIGNMENT_ANNOTATIONS:-}"
SKIP_MISSING="${SUBGOAL_SKIP_MISSING:-0}"

if [[ "${SUBGOAL_MEMORY_GUARDED:-0}" != "1" ]]; then
    exec python "${SCRIPT_DIR}/subgoal_memory_guard.py" bash "${BASH_SOURCE[0]}" "$@"
fi

# Bound native CPU thread pools as well as the TFDS read buffers.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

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
        --alignment-method "${ALIGNMENT_METHOD}"
        --num-workers "${NUM_WORKERS}"
        --worker-index "${worker}"
    )
    if [[ "${ALIGNMENT_METHOD}" == "monotone_ot" ]]; then
        audit_part="${OUTPUT%.jsonl}.alignment.part-${worker}.jsonl"
        args+=(--alignment-audit-output "${audit_part}" --audit-episodes "${AUDIT_EPISODES}")
    fi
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
has_rows=0
for worker in "${!PIDS[@]}"; do
    if ! wait "${PIDS[worker]}"; then
        echo "Worker ${worker} failed; inspect ${PARTS[worker]}.log" >&2
        status=1
    elif [[ -s "${PARTS[worker]}" ]]; then
        has_rows=1
    fi
done
if (( status != 0 )); then
    exit "${status}"
fi

if (( has_rows == 0 )); then
    echo "All worker shards are empty. Inspect the worker logs before training." >&2
    exit 1
fi

cat -- "${PARTS[@]}" >"${OUTPUT}"

if [[ "${ALIGNMENT_METHOD}" == "monotone_ot" ]]; then
    declare -a AUDIT_PARTS=()
    for ((worker = 0; worker < NUM_WORKERS; worker++)); do
        AUDIT_PARTS+=("${OUTPUT%.jsonl}.alignment.part-${worker}.jsonl")
    done
    cat -- "${AUDIT_PARTS[@]}" >"${OUTPUT%.jsonl}.alignment.jsonl"
    echo "Combined OT audits into ${OUTPUT%.jsonl}.alignment.jsonl"
fi

echo "Combined ${NUM_WORKERS} shards into ${OUTPUT}"
wc -l "${OUTPUT}"
if [[ "${ALIGNMENT_METHOD}" == "monotone_ot" ]]; then
    echo "OT targets are soft probabilities in [0, 1]; inspect the audit records before training."
else
    echo "Positive examples: $(grep -c '"label": 1' "${OUTPUT}" || true)"
    echo "Negative examples: $(grep -c '"label": 0' "${OUTPUT}" || true)"
fi

