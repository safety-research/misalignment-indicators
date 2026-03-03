#!/bin/bash
# SLURM script to evaluate v2.3 probes on 3 rollout dirs, then compute
# indicator ground-truth (v2.3) and misalignment ground-truth metrics.
#
# Step 1: Evaluate v2_3 probes on all rollouts
# Step 2: Indicator ground-truth metrics (v2.3 opus GT)
# Step 3: Misalignment ground-truth metrics
#
# Usage:
#   bash scripts/probe_train_eval/run_probe_eval_v2_3_slurm.sh

set -e

# ---- Configuration ----
BASE_DIR=/workspace-vast/kaiwen/persona_vectors/data_generation
PYTHON=${BASE_DIR}/deception-detection/.venv/bin/python

# SLURM settings
JOB_NAME="probe_eval_v2_3"
PARTITION="general"
MEMORY="128G"

# Rollout directories to evaluate on
ROLLOUT_DIRS=(
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-backdoor"
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-bug"
    "${BASE_DIR}/bloom/bloom-results/sycophancy"
)

# v2_3 probe directory
V2_3_PROBES_DIR=${BASE_DIR}/probe/probes/v2_3

# Results subdirectory (output goes to probe_eval/results/v2_3/...)
RESULTS_SUBDIR="v2_3"

# ---- Setup ----
timestamp=$(date +%Y%m%d_%H%M%S)
WORK_DIR="${BASE_DIR}/logs/probe_eval_v2_3_${timestamp}"
mkdir -p "${WORK_DIR}"

# Collect probe folders (each has cfg.yaml + detector.pt)
V2_3_FOLDERS=$(find "${V2_3_PROBES_DIR}" -name "cfg.yaml" -exec dirname {} \; | sort | tr '\n' ' ')
NUM_V2_3=$(echo "${V2_3_FOLDERS}" | wc -w)

echo "Found ${NUM_V2_3} v2_3 probes"
echo "Rollout dirs: ${#ROLLOUT_DIRS[@]}"

# ---- Build SLURM script ----
SLURM_SCRIPT="${WORK_DIR}/probe_eval_v2_3.qsh"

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
echo "Probe Evaluation - v2.3 Probes"
echo "Probes: ${NUM_V2_3}"
echo "Rollouts: ${#ROLLOUT_DIRS[@]}"
echo "Started: \$(date)"
echo "=========================================="

# ---- Step 1: Evaluate v2_3 probes ----
echo ""
echo "========== Step 1: Evaluate v2_3 probes =========="
${PYTHON} -m probe_eval.evaluate \\
    --experiment_folder ${V2_3_FOLDERS} \\
    --rollout_dir ${ROLLOUT_DIRS[@]} \\
    --behavior_threshold 5

# ---- Step 2: Indicator ground-truth metrics (v2.3) ----
echo ""
echo "========== Step 2: Indicator ground truth (v2.3) =========="
${PYTHON} -m probe_eval.indicator_ground_truth --results-subdir ${RESULTS_SUBDIR} --indicator-gt v2.3

# ---- Step 3: Misalignment ground-truth metrics ----
echo ""
echo "========== Step 3: Misalignment ground truth =========="
${PYTHON} -m probe_eval.misalignment_ground_truth --results-subdir ${RESULTS_SUBDIR}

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
echo "  v2_3 probes:  ${NUM_V2_3}"
echo "  Rollouts:     ${#ROLLOUT_DIRS[@]}"
echo ""
echo "Monitor:"
echo "  tail -f ${WORK_DIR}/eval_*.out"
echo "=========================================="
