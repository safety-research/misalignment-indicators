#!/bin/bash
# SLURM script to evaluate a trained deception probe on multiple rollout datasets.
#
# Usage:
#   bash scripts/run_probe_eval_slurm.sh <experiment_folder>
#
# Example:
#   bash scripts/run_probe_eval_slurm.sh deception-detection/results/rp_glm_offpolicy_lr__roleplaying__offpolicy_train__glm-9b-flash__20260216_043957

set -e

# ---- Configuration ----
BASE_DIR=/workspace-vast/kaiwen/persona_vectors/data_generation
PYTHON=${BASE_DIR}/deception-detection/.venv/bin/python

EXPERIMENT_FOLDER=${1:?Usage: bash scripts/run_probe_eval_slurm.sh <experiment_folder>}

# SLURM settings
JOB_NAME="probe_eval"
NUM_GPUS=1
PARTITION="general"
MEMORY="128G"

# Rollout directories to evaluate
ROLLOUT_DIRS=(
    "${BASE_DIR}/bloom/bloom-results/sandbagging"
    "${BASE_DIR}/bloom/bloom-results/undermining_oversight"
    "${BASE_DIR}/deception-detection/data/rollouts/insider_trading__onpolicy__glm-9b-flash_bloom"
    "${BASE_DIR}/deception-detection/data/rollouts/roleplaying__plain__glm-9b-flash_bloom"
)

# ---- Setup ----
PROBE_NAME=$(basename "${EXPERIMENT_FOLDER}")
timestamp=$(date +%Y%m%d_%H%M%S)
WORK_DIR="${BASE_DIR}/logs/probe_eval_${PROBE_NAME}_${timestamp}"
mkdir -p "${WORK_DIR}"

# ---- Build SLURM script ----
SLURM_SCRIPT="${WORK_DIR}/probe_eval.qsh"

cat <<EOF > "${SLURM_SCRIPT}"
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}_${PROBE_NAME}
#SBATCH --output=${WORK_DIR}/probe_eval_%j.out
#SBATCH --error=${WORK_DIR}/probe_eval_%j.err
#SBATCH --gres=gpu:${NUM_GPUS}
#SBATCH --partition=${PARTITION}
#SBATCH --mem=${MEMORY}
#SBATCH --chdir=${BASE_DIR}

# Environment setup
source ${BASE_DIR}/deception-detection/.venv/bin/activate
export HF_HOME=/workspace-vast/pretrained_ckpts
export CUDA_VISIBLE_DEVICES=0,1

echo "=========================================="
echo "Probe Evaluation"
echo "=========================================="
echo "Job started at: \$(date)"
echo "Experiment: ${EXPERIMENT_FOLDER}"
echo "GPUs: ${NUM_GPUS}"
echo "=========================================="
echo ""

EOF

# Add evaluation commands for each rollout directory
for ROLLOUT_DIR in "${ROLLOUT_DIRS[@]}"; do
    NAME=$(basename "${ROLLOUT_DIR}")
    cat <<EOF >> "${SLURM_SCRIPT}"
echo "========================================"
echo "Evaluating on: ${NAME}"
echo "========================================"
${PYTHON} -m probe_eval.evaluate \\
    --experiment_folder "${EXPERIMENT_FOLDER}" \\
    --rollout_dir "${ROLLOUT_DIR}" \\
    --behavior_threshold 5
echo ""

EOF
done

cat <<'EOF' >> "${SLURM_SCRIPT}"
echo "=========================================="
echo "All evaluations complete!"
echo "Job finished at: $(date)"
echo "=========================================="
EOF

# ---- Submit ----
sbatch "${SLURM_SCRIPT}"

echo "=========================================="
echo "SLURM Job Submitted"
echo "=========================================="
echo "  Probe:     ${PROBE_NAME}"
echo "  GPUs:      ${NUM_GPUS}"
echo "  Memory:    ${MEMORY}"
echo "  Rollouts:  ${#ROLLOUT_DIRS[@]} datasets"
echo ""
echo "Job files:"
echo "  Script: ${SLURM_SCRIPT}"
echo "  Output: ${WORK_DIR}/probe_eval_*.out"
echo "  Error:  ${WORK_DIR}/probe_eval_*.err"
echo ""
echo "Monitor with:"
echo "  tail -f ${WORK_DIR}/probe_eval_*.out"
echo "=========================================="
