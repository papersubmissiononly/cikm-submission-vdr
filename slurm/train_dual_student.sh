#!/bin/bash
#SBATCH --job-name=distilvdr_dual
#SBATCH --time=40:00:00
#SBATCH --gpus=h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=256GB
#SBATCH --output=logs/train_dual_%x_%j.out
#SBATCH --error=logs/train_dual_%x_%j.err

# Stage-2 joint refinement: unfreeze query + doc encoders together, optionally
# add a contrastive (InfoNCE / KL) auxiliary loss on top of the alignment loss.
#
# Usage:
#   sbatch slurm/train_dual_student.sh configs/contrastive/align_only.yaml
#   sbatch slurm/train_dual_student.sh configs/contrastive/kl_1.0.yaml

set -euo pipefail

: "${PROJECT_ROOT:?PROJECT_ROOT must be set (export PROJECT_ROOT=...)}"
: "${CONDA_ENV:=distilvdr}"

module load mamba || true
module load gcc/13.3.0 || true
module load cuda/12.6.2 || true
source activate "$CONDA_ENV"

export CC=$(which gcc)
export CXX=$(which g++)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID:-$$}
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

cd "$PROJECT_ROOT"

CONFIG=${1:-}
if [ -z "$CONFIG" ]; then
    echo "Usage: sbatch slurm/train_dual_student.sh <config_path>"
    exit 1
fi

MASTER_PORT=$((29500 + ${SLURM_JOB_ID:-0} % 10000))
NPROC=${SLURM_GPUS_ON_NODE:-2}
echo "Using MASTER_PORT=$MASTER_PORT, nproc_per_node=$NPROC"

echo "=== DistilVDR Stage-2 joint training: $CONFIG ==="
echo "Start Time: $(date)"

torchrun --nproc_per_node=$NPROC --master_port=$MASTER_PORT \
    training/train_dual_student.py --config "$CONFIG"

EXIT_CODE=$?
echo "Exit Code: $EXIT_CODE"
echo "End Time: $(date)"
exit $EXIT_CODE
