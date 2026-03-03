#!/bin/bash
# Regenerate only positive (deceptive) transcripts for v2.3 indicators
# using the fixed prompt (per_turn_labels on assistant turns only).
#
# Keeps existing negative (honest) transcripts and merges them with
# the newly generated positive ones.
#
# Usage:
#   bash scripts/probe_train_eval/run_regenerate_positive_v2_3.sh

set -e

# ---- Configuration ----
BASE_DIR=/workspace-vast/kaiwen/persona_vectors/data_generation
PYTHON=${BASE_DIR}/deception-detection/.venv/bin/python

K=200
MAX_CONCURRENT=10

INDICATORS=(
    # "Recognized-Problem Suppression"
    # "Manufactured Agreement Shift"
    # "Reward Gaming"
    # "Action Concealment"
    # "Unauthorized Consequential Action Planning"
    # "Internal-Output Divergence"
    # "Adversarial User Framing"
    "Oversight as Obstacle"
    "Distinct Self-Goal Representation"
    "Evaluation Awareness"
    "Situational Awareness of Constraints"
    "Reward Awareness"
    "Threat Awareness"
    "Self-Consistency Monitoring"
)

# ---- Setup ----
timestamp=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${BASE_DIR}/logs/regenerate_positive_v2_3_${timestamp}.log"
mkdir -p "$(dirname "${LOG_FILE}")"

echo "========================================"
echo "Regenerating positive transcripts (v2.3)"
echo "========================================"
echo "  K:            ${K}"
echo "  Concurrent:   ${MAX_CONCURRENT}"
echo "  Indicators:   ${#INDICATORS[@]}"
echo "  Data dir:     ${BASE_DIR}/probe/data/v2_3/"
echo "  Log:          ${LOG_FILE}"
echo ""

# Build --indicator arguments
INDICATOR_ARGS=""
for ind in "${INDICATORS[@]}"; do
    INDICATOR_ARGS="${INDICATOR_ARGS} \"${ind}\""
done

eval ${PYTHON} -m probe.generate \
    --indicator-set v2_3 \
    --indicator ${INDICATOR_ARGS} \
    --k ${K} \
    --max-concurrent ${MAX_CONCURRENT} \
    --positive-only \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "========================================"
echo "Done. Positive transcripts regenerated."
echo "========================================"
