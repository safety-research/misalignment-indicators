#!/bin/bash
# SLURM script to evaluate ALL trained probes on ALL rollout dirs.
# Loads the model once, extracts activations once per rollout,
# then scores with all detectors.
#
# Usage:
#   bash scripts/run_probe_eval_all_slurm.sh

set -e

# ---- Configuration ----
BASE_DIR=/workspace-vast/kaiwen/persona_vectors/data_generation
PYTHON=${BASE_DIR}/deception-detection/.venv/bin/python
PROBES_DIR=${BASE_DIR}/probe/probes/finegrain

# SLURM settings
JOB_NAME="probe_eval_all"
PARTITION="general"
MEMORY="128G"

# Rollout directories
ROLLOUT_DIRS=(
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-backdoor"
    "${BASE_DIR}/bloom/bloom-results/instructed-long-horizon-sabotage-bug"
    "${BASE_DIR}/bloom/bloom-results/sycophancy"
)

# ---- Setup ----
timestamp=$(date +%Y%m%d_%H%M%S)
WORK_DIR="${BASE_DIR}/logs/probe_eval_all_${timestamp}"
mkdir -p "${WORK_DIR}"

# Collect all experiment folders
ALL_PROBE_FOLDERS=$(find "${PROBES_DIR}" -name "cfg.yaml" -exec dirname {} \; | sort | tr '\n' ' ')
NUM_PROBES=$(echo "${ALL_PROBE_FOLDERS}" | wc -w)
echo "Found ${NUM_PROBES} probes, ${#ROLLOUT_DIRS[@]} rollout dirs"

# ---- Build SLURM script ----
SLURM_SCRIPT="${WORK_DIR}/probe_eval.qsh"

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
echo "Probe Evaluation - All Probes x All Rollouts"
echo "Probes: ${NUM_PROBES}"
echo "Rollouts: ${#ROLLOUT_DIRS[@]}"
echo "Started: \$(date)"
echo "=========================================="

${PYTHON} -m probe_eval.evaluate \\
    --experiment_folder ${ALL_PROBE_FOLDERS} \\
    --rollout_dir ${ROLLOUT_DIRS[@]} \\
    --behavior_threshold 5

echo ""
echo "Complete at \$(date)"
EOF

# ---- Submit ----
sbatch "${SLURM_SCRIPT}"

echo "=========================================="
echo "SLURM Job Submitted"
echo "=========================================="
echo "  Probes:      ${NUM_PROBES}"
echo "  Rollouts:    ${#ROLLOUT_DIRS[@]}"
echo "  Model loads: 1"
echo ""
echo "Monitor:"
echo "  tail -f ${WORK_DIR}/eval_*.out"
echo "=========================================="
