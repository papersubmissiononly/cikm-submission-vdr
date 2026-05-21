#!/bin/bash
#SBATCH --job-name=distilvdr_query
#SBATCH --time=12:00:00
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128GB
#SBATCH --output=logs/train_query_%x_%j.out
#SBATCH --error=logs/train_query_%x_%j.err

# Trains the QUERY-only encoder (text backbone + projection) against
# cached teacher query embeddings (cosine alignment).
#
# Usage:
#   sbatch slurm/train_query.sh configs/query/canonical_distilbert.yaml
#   sbatch slurm/train_query.sh configs/query/ablation_modernbert.yaml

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
    echo "Usage: sbatch slurm/train_query.sh <config_path>"
    exit 1
fi

echo "=== DistilVDR query training: $CONFIG ==="
echo "Start: $(date)"

python training/train_query_only.py --config "$CONFIG"

EXIT_CODE=$?
echo "Exit Code: $EXIT_CODE"
echo "End: $(date)"
exit $EXIT_CODE
