#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE="${AIRVLN_WORKSPACE:-/mnt/sdd/weiguanzhao/AirVLN_ws}"
if [[ ! -d "${WORKSPACE}/ENVs" ]]; then
    echo "Missing AirVLN scene directory: ${WORKSPACE}/ENVs" >&2
    exit 1
fi
# The original server resolves ENVs relative to its working directory's parent.
# Use a private writable runtime directory; leave the external workspace intact.
RUNTIME_PARENT="${AIRVLN_RUNTIME_PARENT:-${REPO_ROOT}/logs/airvln/runtime}"
mkdir -p "${RUNTIME_PARENT}"
RUNTIME_DIR="$(mktemp -d "${RUNTIME_PARENT}/server-XXXXXXXX")"
mkdir -p "${RUNTIME_DIR}/AirVLN"
ln -s "${WORKSPACE}/ENVs" "${RUNTIME_DIR}/ENVs"
LOG_FILE="${RUNTIME_DIR}/server.log"
echo "AirVLN server log: ${LOG_FILE}"
cd "${RUNTIME_DIR}/AirVLN"
python -u "${REPO_ROOT}/AirVLN/airsim_plugin/AirVLNSimulatorServerTool.py" \
    --gpus "${AIRVLN_SIM_GPUS:-0}" --port "${AIRVLN_SIM_PORT:-31000}" 2>&1 | tee "${LOG_FILE}"
