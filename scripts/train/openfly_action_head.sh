#!/bin/bash
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPOSITORY_ROOT}"

OPENFLY_RLDS_ROOT="${OPENFLY_RLDS_ROOT:-/mnt/sdc/weiguanzhao/OpenFly-rlds-my}"
export OPENFLY_RLDS_ROOT
export OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER="${OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER:-32}"
if [[ ! "${OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER}" =~ ^[1-9][0-9]*$ ]]; then
    echo "OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER must be a positive integer" >&2
    exit 1
fi
if [[ ! -d "${OPENFLY_RLDS_ROOT}/vln_history" ]]; then
    echo "Missing ${OPENFLY_RLDS_ROOT}/vln_history" >&2
    exit 1
fi

MODEL_PATH="${MODEL_PATH:-a8cheng/navila-llama3-8b-8f}"
TRAIN_MODE="${TRAIN_MODE:-frozen}"
case "${TRAIN_MODE}" in
    frozen)
        LORA_ENABLED=False
        DEFAULT_OUTPUT_DIR=./checkpoints/navila-openfly-action-head
        ;;
    lora)
        LORA_ENABLED=True
        DEFAULT_OUTPUT_DIR=./checkpoints/navila-openfly-action-head-lora
        ;;
    *)
        echo "TRAIN_MODE must be frozen or lora; got '${TRAIN_MODE}'" >&2
        exit 1
        ;;
esac
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"
OUTPUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUTPUT_DIR}}"
TRAIN_LOG_DIR="${TRAIN_LOG_DIR:-${OUTPUT_DIR}/logs}"
TRAIN_RUN_ID="${TRAIN_RUN_ID:-$(date '+%Y%m%d-%H%M%S')}"
TRAIN_LOG_FILE="${TRAIN_LOG_FILE:-${TRAIN_LOG_DIR}/train-${TRAIN_RUN_ID}.log}"
# Bound TFDS's upstream queues as well as the final step prefetch. These
# environment variables are also honored when train_mem.py is run directly.
export OPENFLY_RLDS_READ_CYCLE_LENGTH="${OPENFLY_RLDS_READ_CYCLE_LENGTH:-1}"
export OPENFLY_RLDS_READ_BLOCK_LENGTH="${OPENFLY_RLDS_READ_BLOCK_LENGTH:-1}"
export OPENFLY_RLDS_READ_PARALLEL_CALLS="${OPENFLY_RLDS_READ_PARALLEL_CALLS:-1}"
export OPENFLY_RLDS_DECODE_PARALLEL_CALLS="${OPENFLY_RLDS_DECODE_PARALLEL_CALLS:-1}"
export OPENFLY_RLDS_CYCLE_LENGTH="${OPENFLY_RLDS_CYCLE_LENGTH:-2}"
export OPENFLY_RLDS_PARALLEL_CALLS="${OPENFLY_RLDS_PARALLEL_CALLS:-1}"
export OPENFLY_RLDS_PREFETCH="${OPENFLY_RLDS_PREFETCH:-1}"
export OPENFLY_RLDS_THREADPOOL_SIZE="${OPENFLY_RLDS_THREADPOOL_SIZE:-4}"
export OPENFLY_MEMORY_LOG_DIR="${OPENFLY_MEMORY_LOG_DIR-${TRAIN_LOG_DIR}/memory-${TRAIN_RUN_ID}}"
export OPENFLY_MEMORY_LOG_INTERVAL="${OPENFLY_MEMORY_LOG_INTERVAL:-5}"
export OPENFLY_MEMORY_LOG_STEPS="${OPENFLY_MEMORY_LOG_STEPS:-50}"
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-0.5}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
MAX_STEPS="${MAX_STEPS:--1}"
SAVE_STEPS="${SAVE_STEPS:-200}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
TRAINABLE_PARAMS_FP32="${TRAINABLE_PARAMS_FP32:-True}"
FAIL_ON_NONFINITE="${FAIL_ON_NONFINITE:-True}"
ALLOW_AUTO_RESUME="${ALLOW_AUTO_RESUME:-0}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"
IGKS_DEVICE="${IGKS_DEVICE:-cpu}"
IGKS_MODE="${IGKS_MODE:-disabled}"
IGKS_KEYFRAME_CACHE="${IGKS_KEYFRAME_CACHE:-}"
IGKS_BERT_MODEL_PATH="${IGKS_BERT_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/bert}"
IGKS_NOUN_CLASSIFIER_PATH="${IGKS_NOUN_CLASSIFIER_PATH:-${IGKS_BERT_MODEL_PATH}/bert_scene_object_classifier.pt}"
IGKS_SIGLIP_MODEL_PATH="${IGKS_SIGLIP_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224}"
IGKS_DETECTOR_MODEL_PATH="${IGKS_DETECTOR_MODEL_PATH:-/mnt/sdc/weiguanzhao/Navila-W-Journal/keyframe/yolov8n.pt}"

case "${IGKS_MODE}" in
    online|offline)
        IGKS_ENABLED=True
        ;;
    disabled)
        IGKS_ENABLED=False
        ;;
    *)
        echo "IGKS_MODE must be online, offline, or disabled; got '${IGKS_MODE}'" >&2
        exit 1
        ;;
esac
if [[ "${IGKS_MODE}" == "offline" ]]; then
    if [[ -z "${IGKS_KEYFRAME_CACHE}" || ! -f "${IGKS_KEYFRAME_CACHE}" ]]; then
        echo "IGKS_MODE=offline requires IGKS_KEYFRAME_CACHE to name an existing cache file" >&2
        exit 1
    fi
else
    IGKS_KEYFRAME_CACHE=""
fi

# A warm start loads MODEL_PATH into a fresh run with a new optimizer. Do not
# silently override it with a potentially corrupt checkpoint in OUTPUT_DIR.
if [[ "${ALLOW_AUTO_RESUME}" != "1" ]]; then
    if [[ -f "${OUTPUT_DIR}/config.json" ]]; then
        echo "OUTPUT_DIR already contains a saved model. Choose a new OUTPUT_DIR." >&2
        exit 1
    fi
    for candidate in "${OUTPUT_DIR}"/checkpoint-*; do
        if [[ -d "${candidate}" ]]; then
            echo "OUTPUT_DIR contains checkpoints. Choose a new OUTPUT_DIR for a warm start from MODEL_PATH, or explicitly set ALLOW_AUTO_RESUME=1." >&2
            exit 1
        fi
    done
fi

mkdir -p "${TRAIN_LOG_DIR}" "$(dirname -- "${TRAIN_LOG_FILE}")"

{
echo "Training log: ${TRAIN_LOG_FILE}"
echo "Output directory: ${OUTPUT_DIR}"
echo "Model source: ${MODEL_PATH}; auto-resume allowed: ${ALLOW_AUTO_RESUME}"
echo "Training mode: ${TRAIN_MODE}; LoRA rank: ${LORA_R}; alpha: ${LORA_ALPHA}; dropout: ${LORA_DROPOUT}"
echo "LoRA LLM targets: ${LORA_TARGET_MODULES}"
echo "Learning rate: ${LEARNING_RATE}; max gradient norm: ${MAX_GRAD_NORM}"
echo "Per-device batch: ${PER_DEVICE_TRAIN_BATCH_SIZE}; gradient accumulation: ${GRADIENT_ACCUMULATION_STEPS}; GPUs: ${GPUS_PER_NODE}"
echo "RLDS episode shuffle buffer per process: ${OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER}"
echo "Bounded TFDS read/decode parallel calls: ${OPENFLY_RLDS_READ_PARALLEL_CALLS}/${OPENFLY_RLDS_DECODE_PARALLEL_CALLS}; episode cycle: ${OPENFLY_RLDS_CYCLE_LENGTH}; step prefetch: ${OPENFLY_RLDS_PREFETCH}"
echo "Per-rank CPU memory logs: ${OPENFLY_MEMORY_LOG_DIR:-disabled}"
echo "FP32 trainable parameters: ${TRAINABLE_PARAMS_FP32}; fail on non-finite: ${FAIL_ON_NONFINITE}"

torchrun --standalone --nnodes=1 --nproc_per_node="${GPUS_PER_NODE}" --master_port="${MASTER_PORT}" \
    llava/train/train_mem.py \
    --model_name_or_path "${MODEL_PATH}" \
    --version llama_3 \
    --data_mixture openfly \
    --vision_tower google/siglip-so400m-patch14-384 \
    --mm_vision_select_feature cls_patch \
    --mm_projector mlp_downsample \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --num_video_frames 8 \
    --enable_action_head True \
    --enable_history_mamba True \
    --history_num_frames 4 \
    --enable_igks "${IGKS_ENABLED}" \
    --igks_mode "${IGKS_MODE}" \
    --igks_keyframe_cache "${IGKS_KEYFRAME_CACHE}" \
    --igks_threshold_scale 0.5 \
    --igks_redundancy_threshold 0.9 \
    --igks_device "${IGKS_DEVICE}" \
    --igks_bert_model_path "${IGKS_BERT_MODEL_PATH}" \
    --igks_noun_classifier_path "${IGKS_NOUN_CLASSIFIER_PATH}" \
    --igks_siglip_model_path "${IGKS_SIGLIP_MODEL_PATH}" \
    --igks_detector_model_path "${IGKS_DETECTOR_MODEL_PATH}" \
    --num_actions 10 \
    --action_head_dropout 0.1 \
    --action_loss_weight 1.0 \
    --tune_action_head True \
    --tune_history_mamba True \
    --tune_history_projector True \
    --tune_vision_tower False \
    --tune_mm_projector True \
    --tune_language_model False \
    --lora_enable "${LORA_ENABLED}" \
    --lora_llm "${LORA_ENABLED}" \
    --lora_vt False \
    --lora_r "${LORA_R}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_dropout "${LORA_DROPOUT}" \
    --lora_target_modules "${LORA_TARGET_MODULES}" \
    --image_aspect_ratio resize \
    --bf16 True \
    --trainable_params_fp32 "${TRAINABLE_PARAMS_FP32}" \
    --fail_on_nonfinite "${FAIL_ON_NONFINITE}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
    --max_steps "${MAX_STEPS}" \
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
    --dispatch_batches False \
    --ddp_find_unused_parameters False \
    --save_strategy steps \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit "${SAVE_TOTAL_LIMIT}" \
    --learning_rate "${LEARNING_RATE}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --max_grad_norm "${MAX_GRAD_NORM}" \
    --warmup_ratio "${WARMUP_RATIO}" \
    --lr_scheduler_type cosine \
    --logging_steps "${LOGGING_STEPS}" \
    --logging_nan_inf_filter False \
    --tf32 True \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 0 \
    --lazy_preprocess True \
    --report_to none "$@"
} 2>&1 | tee -a "${TRAIN_LOG_FILE}"
