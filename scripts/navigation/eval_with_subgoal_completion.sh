#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
OPENFLY_ROOT="${REPO_ROOT}/OpenFly-Platform"
EVAL_LOG_DIR="${OPENFLY_EVAL_LOG_DIR:-${REPO_ROOT}/logs/eval}"
EVAL_RUN_ID="${OPENFLY_EVAL_RUN_ID:-$(date '+%Y%m%d-%H%M%S')}"
export OPENFLY_EVAL_RUN_ID="${EVAL_RUN_ID}"
EVAL_LOG_FILE="${OPENFLY_EVAL_LOG_FILE:-${EVAL_LOG_DIR}/eval-${EVAL_RUN_ID}.log}"
export OPENFLY_EVAL_RESULTS_PATH="${OPENFLY_EVAL_RESULTS_PATH:-${EVAL_LOG_DIR}/eval-${EVAL_RUN_ID}.samples.jsonl}"
export OPENFLY_EVAL_SUMMARY_PATH="${OPENFLY_EVAL_SUMMARY_PATH:-${EVAL_LOG_DIR}/eval-${EVAL_RUN_ID}.summary.json}"

export NAVILA_MODEL_PATH="${NAVILA_MODEL_PATH:-${REPO_ROOT}/checkpoints/navila-openfly-dual-stream/checkpoint-2000}"
export NAVILA_EVAL_DEVICE="${NAVILA_EVAL_DEVICE:-cuda:0}"

export SUBGOAL_COMPLETION_METHOD="${SUBGOAL_COMPLETION_METHOD:-temporal_gru}"
if [[ "${SUBGOAL_COMPLETION_METHOD}" == "dillm_mfd" ]]; then
    DEFAULT_COMPLETION_CHECKPOINT="${REPO_ROOT}/checkpoints/subgoal_completion/dillm_mfd/best.pt"
else
    DEFAULT_COMPLETION_CHECKPOINT="${REPO_ROOT}/checkpoints/subgoal_completion/best.pt"
fi
export SUBGOAL_COMPLETION_CHECKPOINT="${SUBGOAL_COMPLETION_CHECKPOINT:-${DEFAULT_COMPLETION_CHECKPOINT}}"
export SUBGOAL_COMPLETION_DEVICE="${SUBGOAL_COMPLETION_DEVICE:-cpu}"
export SUBGOAL_COMPLETION_THRESHOLD="${SUBGOAL_COMPLETION_THRESHOLD:-0.7}"
export SUBGOAL_COMPLETION_CONFIRMATION_FRAMES="${SUBGOAL_COMPLETION_CONFIRMATION_FRAMES:-2}"
export SUBGOAL_COMPLETION_MIN_STEPS="${SUBGOAL_COMPLETION_MIN_STEPS:-3}"
export SUBGOAL_ALLOW_UNCONFIRMED_FINAL_STOP="${SUBGOAL_ALLOW_UNCONFIRMED_FINAL_STOP:-0}"
export SUBGOAL_STOP_ON_FINAL_ENTRY="${SUBGOAL_STOP_ON_FINAL_ENTRY:-0}"

export SUBGOAL_SIGLIP_MODEL_PATH="${SUBGOAL_SIGLIP_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224}"
export SUBGOAL_SIGLIP_DEVICE="${SUBGOAL_SIGLIP_DEVICE:-cuda:1}"
export OPENFLY_DECOMPOSITION_ROOT="${OPENFLY_DECOMPOSITION_ROOT:-/mnt/sdc/weiguanzhao/Navila-W-Journal/data/decompositions/eval}"
export OPENFLY_EVAL_INFO="${OPENFLY_EVAL_INFO:-configs/eval.json}"

export NAVILA_ENABLE_IGKS="${NAVILA_ENABLE_IGKS:-1}"
export IGKS_DEVICE="${IGKS_DEVICE:-cuda:2}"
export IGKS_BERT_MODEL_PATH="${IGKS_BERT_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/bert}"
export IGKS_NOUN_CLASSIFIER_PATH="${IGKS_NOUN_CLASSIFIER_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/bert/bert_scene_object_classifier.pt}"
export IGKS_SIGLIP_MODEL_PATH="${IGKS_SIGLIP_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224}"
export IGKS_DETECTOR_MODEL_PATH="${IGKS_DETECTOR_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/keyframe/yolov8n.pt}"
export IGKS_SPACY_MODEL="${IGKS_SPACY_MODEL:-en_core_web_sm}"

mkdir -p "${EVAL_LOG_DIR}" "$(dirname -- "${EVAL_LOG_FILE}")"

{
if [[ ! -f "${NAVILA_MODEL_PATH}/config.json" ]]; then
    echo "NaVILA checkpoint not found: ${NAVILA_MODEL_PATH}" >&2
    exit 1
fi
if [[ ! -f "${SUBGOAL_COMPLETION_CHECKPOINT}" ]]; then
    echo "Completion checkpoint not found: ${SUBGOAL_COMPLETION_CHECKPOINT}" >&2
    echo "Run scripts/navigation/train_subgoal_completion.sh first." >&2
    exit 1
fi
if [[ ! -d "${OPENFLY_DECOMPOSITION_ROOT}" ]]; then
    echo "Evaluation decomposition directory not found: ${OPENFLY_DECOMPOSITION_ROOT}" >&2
    exit 1
fi
if [[ ! -d "${SUBGOAL_SIGLIP_MODEL_PATH}" ]]; then
    echo "SigLIP model directory not found: ${SUBGOAL_SIGLIP_MODEL_PATH}" >&2
    exit 1
fi

echo "NaVILA checkpoint: ${NAVILA_MODEL_PATH}"
echo "Completion checkpoint: ${SUBGOAL_COMPLETION_CHECKPOINT}"
echo "Completion method: ${SUBGOAL_COMPLETION_METHOD}"
echo "Stop immediately on final subgoal entry: ${SUBGOAL_STOP_ON_FINAL_ENTRY}"
echo "Decompositions: ${OPENFLY_DECOMPOSITION_ROOT}"
echo "Evaluation config: ${OPENFLY_EVAL_INFO}"
echo "Evaluation log: ${EVAL_LOG_FILE}"
echo "Per-sample results: ${OPENFLY_EVAL_RESULTS_PATH}"
echo "Summary: ${OPENFLY_EVAL_SUMMARY_PATH}"

cd "${OPENFLY_ROOT}"
python train/eval.py
} 2>&1 | tee -a "${EVAL_LOG_FILE}"

