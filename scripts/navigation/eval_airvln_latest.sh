#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

CHECKPOINT_ROOT="${NAVILA_CHECKPOINT_ROOT:-/mnt/sdb/weiguanzhao/navila-airvln-history-grid6-rerun}"

if [[ -n "${NAVILA_MODEL_PATH:-}" ]]; then
    CHECKPOINT="${NAVILA_MODEL_PATH}"
else
    if [[ ! -d "${CHECKPOINT_ROOT}" ]]; then
        echo "Checkpoint output directory not found: ${CHECKPOINT_ROOT}" >&2
        echo "Set NAVILA_CHECKPOINT_ROOT to the compressed training output directory." >&2
        exit 1
    fi

    CHECKPOINT=""
    while IFS= read -r candidate; do
        if [[ -f "${candidate}/config.json" \
            && -f "${candidate}/adapter_model.safetensors" \
            && -f "${candidate}/non_lora_trainables.bin" ]]; then
            CHECKPOINT="${candidate}"
        fi
    done < <(find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -print | sort -V)

    if [[ -z "${CHECKPOINT}" ]]; then
        echo "No complete LoRA checkpoints found under: ${CHECKPOINT_ROOT}" >&2
        echo "Wait for a checkpoint save, or set NAVILA_MODEL_PATH to a complete checkpoint." >&2
        exit 1
    fi
fi

if [[ ! -f "${CHECKPOINT}/config.json" ]]; then
    echo "NaVILA checkpoint not found or incomplete: ${CHECKPOINT}" >&2
    exit 1
fi

export NAVILA_MODEL_PATH="${CHECKPOINT}"
export AIRVLN_SPLIT="${AIRVLN_SPLIT:-val_seen}"

echo "Selected latest checkpoint: ${NAVILA_MODEL_PATH}"
echo "Evaluation split: ${AIRVLN_SPLIT}"
echo "Maximum native steps per episode: ${AIRVLN_MAX_STEPS:-100}"

exec bash "${SCRIPT_DIR}/eval_airvln_7600.sh" \
    --max-steps "${AIRVLN_MAX_STEPS:-100}" \
    "$@"
