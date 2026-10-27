#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

DATA="${SUBGOAL_COMPLETION_DATA:-${REPO_ROOT}/data/subgoal_completion/train.jsonl}"
OUTPUT="${SUBGOAL_COMPLETION_CHECKPOINT:-${REPO_ROOT}/checkpoints/subgoal_completion/best.pt}"
MODEL="${SUBGOAL_COMPLETION_MODEL:-temporal_gru}"
LOG_DIR="${SUBGOAL_TRAIN_LOG_DIR:-${REPO_ROOT}/logs/subgoal_completion/train}"
RUN_ID="${SUBGOAL_TRAIN_RUN_ID:-$(date '+%Y%m%d-%H%M%S')}"
LOG_FILE="${SUBGOAL_TRAIN_LOG_FILE:-${LOG_DIR}/train-${RUN_ID}.log}"
METRICS_FILE="${SUBGOAL_TRAIN_METRICS:-${LOG_DIR}/train-${RUN_ID}.metrics.json}"
TRAIN_GPU="${SUBGOAL_TRAIN_GPU:-0}"
EPOCHS="${SUBGOAL_TRAIN_EPOCHS:-20}"
BATCH_SIZE="${SUBGOAL_TRAIN_BATCH_SIZE:-128}"
LEARNING_RATE="${SUBGOAL_TRAIN_LEARNING_RATE:-1e-3}"
WEIGHT_DECAY="${SUBGOAL_TRAIN_WEIGHT_DECAY:-1e-4}"
MAX_SEQUENCE_LENGTH="${SUBGOAL_MAX_SEQUENCE_LENGTH:-16}"
VALIDATION_FRACTION="${SUBGOAL_VALIDATION_FRACTION:-0.1}"
SEED="${SUBGOAL_TRAIN_SEED:-42}"

if [[ ! -s "${DATA}" ]]; then
    echo "Completion training data not found or empty: ${DATA}" >&2
    echo "Run scripts/navigation/build_subgoal_completion_data.sh first." >&2
    exit 1
fi

mkdir -p "$(dirname -- "${OUTPUT}")" "${LOG_DIR}" "$(dirname -- "${LOG_FILE}")"

{
echo "Training temporal subgoal-completion classifier"
echo "Data: ${DATA}"
echo "Checkpoint: ${OUTPUT}"
echo "Model: ${MODEL}"
echo "Training log: ${LOG_FILE}"
echo "Metrics: ${METRICS_FILE}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" python "${REPO_ROOT}/scripts/train_subgoal_completion.py" \
    --data "${DATA}" \
    --output "${OUTPUT}" \
    --metrics-output "${METRICS_FILE}" \
    --model "${MODEL}" \
    --device cuda:0 \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --learning-rate "${LEARNING_RATE}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --max-sequence-length "${MAX_SEQUENCE_LENGTH}" \
    --validation-fraction "${VALIDATION_FRACTION}" \
    --seed "${SEED}"
} 2>&1 | tee -a "${LOG_FILE}"

