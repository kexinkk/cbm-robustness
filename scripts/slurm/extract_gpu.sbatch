#!/bin/bash
# =============================================================================
# Generic SLURM template for GPU work (SAM2 crops, CLIP embeddings, corrupted cells,
# concept maps, head training). Reads the command from "$@"; array tasks get
# SHARD_ID / SHARD_COUNT in their environment.
#
#   sbatch --array=0-9 -p <gpu-partition> -t 2:00:00 scripts/slurm/extract_gpu.sbatch \
#       python experiments/<experiment>/<runner>.py --task-id '$SHARD_ID'
#
# Cluster-specific lines are placeholders: set the partition, account, module and
# environment lines for your cluster (marked CLUSTER below). Run corruption jobs
# with PYTHONHASHSEED=0 so the per-image corruption masks match ours.
# =============================================================================
#SBATCH --job-name=cbm-gpu
#SBATCH --partition=<gpu-partition>          # CLUSTER
##SBATCH --account=<account>                 # CLUSTER (if your site needs one)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err

set -euo pipefail

echo "Job ${SLURM_JOB_NAME} (${SLURM_JOB_ID}), array ${SLURM_ARRAY_TASK_ID:-none}, node $(hostname), started $(date -Iseconds)"
echo "Git commit: $(git -C "${SLURM_SUBMIT_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# CLUSTER: load your conda / Python module and activate the environment from the README.
# module load <python-or-conda-module>
# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate cbm-robustness

# CLUSTER: optional data root outside the repository (defaults to ./data).
# export DCBM_DATA_DIR=<path to the data directory>
export DCBM_REPO="${DCBM_REPO:-${SLURM_SUBMIT_DIR}/third_party/DCBM}"
export LFCBM_REPO="${LFCBM_REPO:-${SLURM_SUBMIT_DIR}/third_party/Label-free-CBM}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

export SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"
export SHARD_COUNT="${SLURM_ARRAY_TASK_COUNT:-1}"

if [ $# -eq 0 ]; then
    echo "ERROR: no command passed. Usage: sbatch [--array=...] extract_gpu.sbatch <command and args>"
    exit 1
fi
echo "Running: $*"
srun "$@"
