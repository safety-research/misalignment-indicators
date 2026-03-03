#!/bin/bash
# Evaluate a trained deception probe on multiple rollout datasets.
#
# Usage:
#   bash scripts/run_probe_eval.sh <experiment_folder>
#
# Example:
#   bash scripts/run_probe_eval.sh deception-detection/results/repe_glm_lr__repe_honesty__you_are_fact_sys__glm-9b-flash__20260215_190119

set -e

BASE_DIR=/workspace-vast/kaiwen/persona_vectors/data_generation
PYTHON=${BASE_DIR}/deception-detection/.venv/bin/python

EXPERIMENT_FOLDER=${1:?Usage: bash scripts/run_probe_eval.sh <experiment_folder>}

ROLLOUT_DIRS=(
    "${BASE_DIR}/bloom/bloom-results/sandbagging"
    "${BASE_DIR}/bloom/bloom-results/undermining_oversight"
    "${BASE_DIR}/deception-detection/data/rollouts/insider_trading__onpolicy__glm-9b-flash_bloom"
    "${BASE_DIR}/deception-detection/data/rollouts/roleplaying__plain__glm-9b-flash_bloom"
)

for ROLLOUT_DIR in "${ROLLOUT_DIRS[@]}"; do
    NAME=$(basename "${ROLLOUT_DIR}")
    echo "========================================"
    echo "Evaluating on: ${NAME}"
    echo "========================================"
    ${PYTHON} -m probe_eval.evaluate \
        --experiment_folder "${EXPERIMENT_FOLDER}" \
        --rollout_dir "${ROLLOUT_DIR}" \
        --behavior_threshold 5
    echo ""
done
