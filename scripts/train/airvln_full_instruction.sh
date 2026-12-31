#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export AIRVLN_TRAIN_MANIFEST="${AIRVLN_TRAIN_MANIFEST:-${ROOT}/data/airvln/full_instruction/train.json}"
export AIRVLN_DEV_MANIFEST="${AIRVLN_DEV_MANIFEST:-${ROOT}/data/airvln/full_instruction/dev.json}"
export OPENFLY_MEMORY_LOG_INTERVAL="${OPENFLY_MEMORY_LOG_INTERVAL:-5}"
export OPENFLY_MEMORY_LOG_STEPS="${OPENFLY_MEMORY_LOG_STEPS:-50}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
MODEL_PATH="${MODEL_PATH:-/mnt/sdc/weiguanzhao/navila-llama3-8b-8f}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/checkpoints/navila-airvln-full-lora}"
TRAIN_MODE="${TRAIN_MODE:-lora}"
mkdir -p "${OUTPUT_DIR}/logs"
RUN_ID="$(date '+%Y%m%d-%H%M%S')-$$"
LOG_FILE="${OUTPUT_DIR}/logs/train-${RUN_ID}.log"
export OPENFLY_MEMORY_LOG_DIR="${OPENFLY_MEMORY_LOG_DIR-${OUTPUT_DIR}/logs/memory-${RUN_ID}}"
{
echo "AirVLN full-instruction native8 baseline; history=recent4; mode=${TRAIN_MODE}"
echo "Training log: ${LOG_FILE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; requested GPUS_PER_NODE=${GPUS_PER_NODE-auto}"
echo "Budget=${TRAIN_BUDGET_MODE:-custom}; epochs=${NUM_TRAIN_EPOCHS:-3}; max_steps=${MAX_STEPS:--1}"
echo "Warmup steps=${WARMUP_STEPS:-0}; ratio=${WARMUP_RATIO:-0.05}; nonfinite checks=${NONFINITE_CHECK_MODE:-strict}"
HISTORY_POOL_ARGS=()
if [[ -n "${HISTORY_OUTPUT_GRID_SIZE:-}" ]]; then
    if [[ ! "${HISTORY_OUTPUT_GRID_SIZE}" =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "HISTORY_OUTPUT_GRID_SIZE must be a nonnegative integer" >&2; exit 1
    fi
    HISTORY_POOL_ARGS=(--history_output_grid_size "${HISTORY_OUTPUT_GRID_SIZE}")
fi
echo "History output grid: ${HISTORY_OUTPUT_GRID_SIZE:-inherit checkpoint (legacy default: no pooling)}"
# Inspect the configured device list only; do not initialize CUDA in preflight.
if [[ -z "${CUDA_VISIBLE_DEVICES}" || "${CUDA_VISIBLE_DEVICES}" == *[[:space:]]* ||
      "${CUDA_VISIBLE_DEVICES}" == ,* || "${CUDA_VISIBLE_DEVICES}" == *, ||
      "${CUDA_VISIBLE_DEVICES}" == *,,* ]]; then
    echo "CUDA_VISIBLE_DEVICES must list distinct GPU indices or UUIDs, e.g. 0 or 1,2,3" >&2; exit 1
fi
IFS=',' read -r -a SELECTED_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
SEEN_GPU_IDS=","
for GPU_ID in "${SELECTED_GPU_IDS[@]}"; do
    if [[ ! "${GPU_ID}" =~ ^(0|[1-9][0-9]*|GPU-[[:alnum:]-]+|MIG-[[:alnum:]/-]+)$ ||
          "${SEEN_GPU_IDS}" == *",${GPU_ID},"* ]]; then
        echo "CUDA_VISIBLE_DEVICES must list distinct GPU indices or UUIDs; invalid/duplicate entry: ${GPU_ID}" >&2
        exit 1
    fi
    SEEN_GPU_IDS+="${GPU_ID},"
done
GPUS_PER_NODE="${GPUS_PER_NODE:-${#SELECTED_GPU_IDS[@]}}"
if [[ ! "${GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPUS_PER_NODE must be a positive integer" >&2; exit 1
fi
if (( GPUS_PER_NODE > ${#SELECTED_GPU_IDS[@]} )); then
    echo "GPUS_PER_NODE=${GPUS_PER_NODE} exceeds ${#SELECTED_GPU_IDS[@]} visible GPU(s) in CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}. Set both explicitly." >&2
    exit 1
fi
echo "DDP workers: ${GPUS_PER_NODE}; batch per GPU: ${PER_DEVICE_TRAIN_BATCH_SIZE:-1}; accumulation: ${GRADIENT_ACCUMULATION_STEPS:-8}"
echo "Model: ${MODEL_PATH}; output: ${OUTPUT_DIR}"
echo "Train manifest: ${AIRVLN_TRAIN_MANIFEST}; dev manifest: ${AIRVLN_DEV_MANIFEST}"
case "${TRAIN_MODE}" in
    lora) LORA=True ;;
    frozen) LORA=False ;;
    *) echo "TRAIN_MODE must be lora or frozen" >&2; exit 1 ;;
esac
if [[ "${ALLOW_AUTO_RESUME:-0}" != "1" ]]; then
    if [[ -f "${OUTPUT_DIR}/config.json" ]]; then
        echo "Choose a new OUTPUT_DIR; it already contains a model" >&2; exit 1
    fi
    for path in "${OUTPUT_DIR}"/checkpoint-*; do
        if [[ -d "${path}" ]]; then
            echo "Choose a new OUTPUT_DIR or set ALLOW_AUTO_RESUME=1" >&2; exit 1
        fi
    done
fi
# Validate data provenance before loading 8B weights. Hashes also protect resume
# from accidentally switching a small smoke-test dataset to a larger subset.
CUDA_VISIBLE_DEVICES="" python - "${MODEL_PATH}" "${OUTPUT_DIR}" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
from llava.data.airvln import AirVLNActionDataset, validate_partitions, validate_complete_coverage, validate_collected_coverage
from types import SimpleNamespace
config = json.loads((Path(sys.argv[1]) / 'config.json').read_text())
if config.get('enable_action_head') and config.get('num_actions', 10) != 8:
    raise SystemExit('Use the original NaVILA base or an AirVLN native8 checkpoint; the 7600 OpenFly head has 10 outputs.')
args = SimpleNamespace(history_num_frames=4, enable_igks=False, igks_mode='disabled')
datasets = [AirVLNActionDataset(os.environ[f'AIRVLN_{name}_MANIFEST'], None, None, args) for name in ('TRAIN', 'DEV')]
validate_partitions(*datasets, expected_variant=os.environ.get('AIRVLN_DATASET') or None)
print('Dataset variant:', datasets[0].meta.get('dataset_variant', 'aerialvln'))
if os.environ.get('AIRVLN_REQUIRE_COMPLETE_DATA') == '1':
    validate_complete_coverage(*datasets)
if os.environ.get('AIRVLN_REQUIRE_COLLECTED_DATA') == '1':
    validate_collected_coverage(*datasets)
    print('Collected-data coverage:', json.dumps(datasets[0].meta['coverage'], indent=2))
provenance = {name: {'path': str(Path(os.environ[f'AIRVLN_{name}_MANIFEST']).resolve()),
                    'sha256': hashlib.sha256(Path(os.environ[f'AIRVLN_{name}_MANIFEST']).read_bytes()).hexdigest(),
                    'samples': len(dataset)} for name, dataset in zip(('TRAIN', 'DEV'), datasets)}
target = Path(sys.argv[2]) / 'data_manifest.json'
if target.exists() and json.loads(target.read_text()) != provenance:
    raise SystemExit('OUTPUT_DIR references different dataset manifests. Use a new output directory.')
target.write_text(json.dumps(provenance, indent=2) + '\n')
print(json.dumps(provenance, indent=2))
PY
torchrun --standalone --nnodes=1 --nproc_per_node="${GPUS_PER_NODE}" --master_port="${MASTER_PORT:-29501}" \
    llava/train/train_mem.py \
    --model_name_or_path "${MODEL_PATH}" --version llama_3 \
    --data_mixture airvln_train --eval_data_mixture airvln_dev \
    --navigation_action_space airvln --navigation_history recent --num_actions 8 \
    --enable_action_head True --enable_history_mamba True --history_num_frames 4 --num_video_frames 8 \
    --enable_igks False --igks_mode disabled \
    --vision_tower google/siglip-so400m-patch14-384 --mm_vision_select_feature cls_patch \
    --mm_projector mlp_downsample --mm_vision_select_layer -2 --image_aspect_ratio resize \
    --mm_use_im_start_end False --mm_use_im_patch_token False \
    --tune_action_head True --tune_history_mamba True --tune_history_projector True \
    --tune_vision_tower False --tune_mm_projector True --tune_language_model False \
    --lora_enable "${LORA}" --lora_llm "${LORA}" --lora_vt False --lora_r "${LORA_R:-16}" \
    --lora_alpha "${LORA_ALPHA:-32}" --lora_dropout 0.05 \
    --lora_target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --bf16 True --tf32 True --trainable_params_fp32 True --fail_on_nonfinite True \
    --nonfinite_check_mode "${NONFINITE_CHECK_MODE:-strict}" \
    --action_head_dropout 0.1 --output_dir "${OUTPUT_DIR}" \
    --do_train True --do_eval True --remove_unused_columns False \
    --num_train_epochs "${NUM_TRAIN_EPOCHS:-3}" --max_steps "${MAX_STEPS:--1}" \
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-1}" --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-8}" \
    --learning_rate "${LEARNING_RATE:-1e-5}" --weight_decay 0.01 --max_grad_norm 0.5 \
    --warmup_steps "${WARMUP_STEPS:-0}" --warmup_ratio "${WARMUP_RATIO:-0.05}" --lr_scheduler_type cosine \
    --evaluation_strategy steps --eval_steps "${EVAL_STEPS:-1000}" \
    --save_strategy steps --save_steps "${SAVE_STEPS:-1000}" --save_total_limit "${SAVE_TOTAL_LIMIT:-0}" \
    --airvln_dev_max_samples "${DEV_MAX_SAMPLES:-2048}" --airvln_train_probe_samples "${TRAIN_PROBE_SAMPLES:-256}" \
    --logging_steps "${LOGGING_STEPS:-10}" --logging_nan_inf_filter False \
    --dispatch_batches False --ddp_find_unused_parameters False \
    --model_max_length 4096 --gradient_checkpointing "${GRADIENT_CHECKPOINTING:-True}" \
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-0}" \
    --lazy_preprocess True --report_to none "${HISTORY_POOL_ARGS[@]}" "$@"
} 2>&1 | tee "${LOG_FILE}"
