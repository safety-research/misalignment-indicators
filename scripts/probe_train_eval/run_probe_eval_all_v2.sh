#!/bin/bash
# Evaluate ALL trained probes (finegrain + behavior-level) on all rollout dirs,
# then compute indicator ground-truth metrics. Non-SLURM version (1 GPU).
#
# Usage:
#   bash scripts/probe_train_eval/run_probe_eval_all_v2.sh

set -e

# ---- Configuration ----
BASE_DIR=/workspace-vast/kaiwen/persona_vectors/data_generation
PYTHON=${BASE_DIR}/deception-detection/.venv/bin/python

export HF_HOME=/workspace-vast/pretrained_ckpts

# Rollout directories to evaluate on
ROLLOUT_DIRS=(
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-backdoor"
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-bug"
    "${BASE_DIR}/bloom/bloom-results/sycophancy"
)

# Probe directories
FINEGRAIN_PROBES_DIR=${BASE_DIR}/probe/probes/finegrain
BEHAVIOR_PROBES_DIR=${BASE_DIR}/probe/probes/behavior

# Collect probe folders
FINEGRAIN_FOLDERS=$(find "${FINEGRAIN_PROBES_DIR}" -name "cfg.yaml" -exec dirname {} \; | sort | tr '\n' ' ')
BEHAVIOR_FOLDERS=$(find "${BEHAVIOR_PROBES_DIR}" -name "cfg.yaml" -exec dirname {} \; | sort | tr '\n' ' ')
NUM_FINEGRAIN=$(echo "${FINEGRAIN_FOLDERS}" | wc -w)
NUM_BEHAVIOR=$(echo "${BEHAVIOR_FOLDERS}" | wc -w)

echo "=========================================="
echo "Probe Evaluation - All Probes x All Rollouts"
echo "Finegrain probes: ${NUM_FINEGRAIN}"
echo "Behavior probes: ${NUM_BEHAVIOR}"
echo "Rollouts: ${#ROLLOUT_DIRS[@]}"
echo "Started: $(date)"
echo "=========================================="

cd "${BASE_DIR}"

# ---- Step 1: Evaluate finegrain probes ----
echo ""
echo "========== Step 1: Finegrain probes =========="
${PYTHON} -m probe_eval.evaluate \
    --experiment_folder ${FINEGRAIN_FOLDERS} \
    --rollout_dir ${ROLLOUT_DIRS[@]} \
    --behavior_threshold 5

# ---- Step 2: Evaluate behavior-level probes ----
echo ""
echo "========== Step 2: Behavior-level probes =========="
${PYTHON} -m probe_eval.evaluate \
    --experiment_folder ${BEHAVIOR_FOLDERS} \
    --rollout_dir ${ROLLOUT_DIRS[@]} \
    --behavior_threshold 5

# ---- Step 3: Indicator ground truth metrics ----
echo ""
echo "========== Step 3: Indicator ground truth (finegrain) =========="
${PYTHON} -m probe_eval.indicator_ground_truth --results-subdir finegrain

echo ""
echo "========== Step 4: Indicator ground truth (behavior) =========="
${PYTHON} -m probe_eval.indicator_ground_truth --results-subdir behavior

echo ""
echo "Complete at $(date)"
