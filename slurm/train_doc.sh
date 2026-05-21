#!/bin/bash
#SBATCH --job-name=distilvdr_doc
#SBATCH --time=48:00:00
#SBATCH --gpus=h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=256GB
#SBATCH --output=logs/train_doc_%x_%j.out
#SBATCH --error=logs/train_doc_%x_%j.err

# Trains the dual-tower DOC encoder (visual + text backbone + projection)
# against the cached teacher embeddings. Multi-GPU via torchrun (DDP).
#
# Usage:
#   sbatch slurm/train_doc.sh configs/doc/canonical_4096d.yaml
#   sbatch slurm/train_doc.sh configs/doc/ablation_tiles_2.yaml
#
# Required environment variables (set before sbatch, or hard-code):
#   PROJECT_ROOT   absolute path to this repo
#   CONDA_ENV      conda env name (default: distilvdr)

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

CONFIG=${1:-configs/doc/canonical_4096d.yaml}

echo "=== DistilVDR doc training: $CONFIG ==="
echo "Start Time: $(date)"

MASTER_PORT=$((29500 + ${SLURM_JOB_ID:-0} % 10000))
NPROC=${SLURM_GPUS_ON_NODE:-2}
echo "Using MASTER_PORT=$MASTER_PORT, nproc_per_node=$NPROC"

torchrun --nproc_per_node=$NPROC --master_port=$MASTER_PORT \
    training/train_doc_only.py --config "$CONFIG"

EXIT_CODE=$?
echo "Exit Code: $EXIT_CODE"
echo "End Time: $(date)"
exit $EXIT_CODE
