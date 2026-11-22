#!/bin/bash
# =============================================================================
# Generic CPU-only SLURM template (cached-feature fits, aggregation, bootstrap CIs).
# Same contract as extract_gpu.sbatch: the command comes from "$@", array tasks get
# SHARD_ID / SHARD_COUNT.
#
#   sbatch --array=0-49 -p <cpu-partition> -t 0:30:00 scripts/slurm/cpu_task.sbatch \
#       python experiments/<experiment>/<runner>.py --cell-index '$SHARD_ID'
#
# Cluster-specific lines are placeholders (marked CLUSTER).
# =============================================================================
#SBATCH --job-name=cbm-cpu
#SBATCH --partition=<cpu-partition>          # CLUSTER
##SBATCH --account=<account>                 # CLUSTER (if your site needs one)
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err

set -euo pipefail

echo "Job ${SLURM_JOB_NAME} (${SLURM_JOB_ID}), array ${SLURM_ARRAY_TASK_ID:-none}, node $(hostname), started $(date -Iseconds)"

# CLUSTER: load your conda / Python module and activate the environment from the README.
# module load <python-or-conda-module>
# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate cbm-robustness

export DCBM_REPO="${DCBM_REPO:-${SLURM_SUBMIT_DIR}/third_party/DCBM}"
export LFCBM_REPO="${LFCBM_REPO:-${SLURM_SUBMIT_DIR}/third_party/Label-free-CBM}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"
export SHARD_COUNT="${SLURM_ARRAY_TASK_COUNT:-1}"

if [ $# -eq 0 ]; then
    echo "ERROR: no command passed. Usage: sbatch [--array=...] cpu_task.sbatch <command and args>"
    exit 1
fi
echo "Running: $*"
srun "$@"
