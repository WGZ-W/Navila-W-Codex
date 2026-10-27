#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

export SUBGOAL_COMPLETION_MODEL="dillm_mfd"
export SUBGOAL_COMPLETION_CHECKPOINT="${SUBGOAL_COMPLETION_CHECKPOINT:-${REPO_ROOT}/checkpoints/subgoal_completion/dillm_mfd/best.pt}"

exec "${SCRIPT_DIR}/train_subgoal_completion.sh"
