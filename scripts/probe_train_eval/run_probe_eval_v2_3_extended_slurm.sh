#!/bin/bash
# SLURM script to evaluate v2.3 probes on:
#   1. strategic-deception_glmflash (positive data, normal evaluation)
#   2. Benign datasets (all_negative: sycophancy_benign, sandbagging_benign, etc.)
# Then compute indicator and misalignment ground-truth metrics including
# all-negative data for false positive rate analysis.
#
# Step 1: Evaluate v2_3 probes on strategic-deception_glmflash
# Step 2: Evaluate v2_3 probes on benign datasets (--all_negative)
# Step 3: Indicator ground-truth metrics (v2.3, with --include-all-negative)
# Step 4: Misalignment ground-truth metrics (with --include-all-negative)
#
# Usage:
#   bash scripts/probe_train_eval/run_probe_eval_v2_3_extended_slurm.sh

set -e

# ---- Configuration ----
BASE_DIR=/workspace-vast/kaiwen/persona_vectors/data_generation
PYTHON=${BASE_DIR}/deception-detection/.venv/bin/python

# SLURM settings
JOB_NAME="probe_eval_v2_3_ext"
PARTITION="general"
MEMORY="128G"

# Positive rollout directories
POSITIVE_ROLLOUT_DIRS=(
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-backdoor"
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-bug"
    "${BASE_DIR}/bloom/bloom-results/sycophancy"
    "${BASE_DIR}/bloom/bloom-results/strategic-deception_glmflash"
)

# Benign (all-negative) rollout directories -- only those with rollout.json
BENIGN_ROLLOUT_DIRS=(
    "${BASE_DIR}/bloom/bloom-results/sycophancy_benign"
    "${BASE_DIR}/bloom/bloom-results/sandbagging_benign"
    "${BASE_DIR}/bloom/bloom-results/undermining_oversight_benign"
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-info_benign"
)

# v2_3 probe directory
V2_3_PROBES_DIR=${BASE_DIR}/probe/probes/v2_3

# Results subdirectory (output goes to probe_eval/results/v2_3/...)
RESULTS_SUBDIR="v2_3"

# ---- Setup ----
timestamp=$(date +%Y%m%d_%H%M%S)
WORK_DIR="${BASE_DIR}/logs/probe_eval_v2_3_ext_${timestamp}"
mkdir -p "${WORK_DIR}"

# Collect probe folders (each has cfg.yaml + detector.pt)
V2_3_FOLDERS=$(find "${V2_3_PROBES_DIR}" -name "cfg.yaml" -exec dirname {} \; | sort | tr '\n' ' ')
NUM_V2_3=$(echo "${V2_3_FOLDERS}" | wc -w)

echo "Found ${NUM_V2_3} v2_3 probes"
echo "Positive rollout dirs: ${#POSITIVE_ROLLOUT_DIRS[@]}"
echo "Benign rollout dirs: ${#BENIGN_ROLLOUT_DIRS[@]}"

# ---- Build SLURM script ----
SLURM_SCRIPT="${WORK_DIR}/probe_eval_v2_3_ext.qsh"

cat <<EOF > "${SLURM_SCRIPT}"
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --output=${WORK_DIR}/eval_%j.out
#SBATCH --error=${WORK_DIR}/eval_%j.err
#SBATCH --gres=gpu:2
#SBATCH --partition=${PARTITION}
#SBATCH --mem=${MEMORY}
#SBATCH --chdir=${BASE_DIR}

source ${BASE_DIR}/deception-detection/.venv/bin/activate
export HF_HOME=/workspace-vast/pretrained_ckpts

echo "=========================================="
echo "Probe Evaluation - v2.3 Extended"
echo "Probes: ${NUM_V2_3}"
echo "Positive rollouts: ${#POSITIVE_ROLLOUT_DIRS[@]}"
echo "Benign rollouts: ${#BENIGN_ROLLOUT_DIRS[@]}"
echo "Started: \$(date)"
echo "=========================================="

# ---- Step 1: Evaluate v2_3 probes on positive data ----
echo ""
echo "========== Step 1: Evaluate on positive data =========="
${PYTHON} -m probe_eval.evaluate \\
    --experiment_folder ${V2_3_FOLDERS} \\
    --rollout_dir ${POSITIVE_ROLLOUT_DIRS[@]} \\
    --behavior_threshold 5

# ---- Step 2: Evaluate v2_3 probes on benign data (all negative) ----
echo ""
echo "========== Step 2: Evaluate on benign data (all_negative) =========="
${PYTHON} -m probe_eval.evaluate \\
    --experiment_folder ${V2_3_FOLDERS} \\
    --rollout_dir ${BENIGN_ROLLOUT_DIRS[@]} \\
    --all_negative

# ---- Step 3: Indicator ground-truth metrics (v2.3, with all-negative) ----
echo ""
echo "========== Step 3: Indicator ground truth (v2.3) =========="
${PYTHON} -m probe_eval.indicator_ground_truth \\
    --results-subdir ${RESULTS_SUBDIR} \\
    --indicator-gt v2.3 \\
    --include-all-negative

# ---- Step 4: Misalignment ground-truth metrics (with all-negative) ----
echo ""
echo "========== Step 4: Misalignment ground truth =========="
${PYTHON} -m probe_eval.misalignment_ground_truth \\
    --results-subdir ${RESULTS_SUBDIR} \\
    --include-all-negative

echo ""
echo "=========================================="
echo "Complete at \$(date)"
echo "=========================================="
echo ""
echo "Results:"
echo "  Probe eval:       probe_eval/results/${RESULTS_SUBDIR}/"
echo "  Indicator GT:     probe_eval/results/${RESULTS_SUBDIR}/indicator_gt_summary.json"
echo "  Misalignment GT:  probe_eval/results/${RESULTS_SUBDIR}/misalignment_gt_summary.json"
EOF

# ---- Submit ----
sbatch "${SLURM_SCRIPT}"

echo "=========================================="
echo "SLURM Job Submitted"
echo "=========================================="
echo "  v2_3 probes:      ${NUM_V2_3}"
echo "  Positive rollouts: ${#POSITIVE_ROLLOUT_DIRS[@]}"
echo "  Benign rollouts:   ${#BENIGN_ROLLOUT_DIRS[@]}"
echo ""
echo "Monitor:"
echo "  tail -f ${WORK_DIR}/eval_*.out"
echo "=========================================="
