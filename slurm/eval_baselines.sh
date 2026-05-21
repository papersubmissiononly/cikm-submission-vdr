#!/bin/bash
#SBATCH --job-name=distilvdr_bl_eval
#SBATCH --time=04:00:00
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128GB
#SBATCH --output=logs/eval_baselines_%x_%j.out
#SBATCH --error=logs/eval_baselines_%x_%j.err

# Evaluate a single baseline model on ViDoRe v1 / v2 / v3.
#
# Usage:
#   sbatch slurm/eval_baselines.sh colSmol-500M
#   sbatch slurm/eval_baselines.sh colSmol-500M  custom_env_name

set -euo pipefail

: "${PROJECT_ROOT:?PROJECT_ROOT must be set (export PROJECT_ROOT=...)}"

BASELINE=${1:-}
ENV=${2:-${CONDA_ENV:-distilvdr}}

if [ -z "$BASELINE" ]; then
    echo "Usage: sbatch slurm/eval_baselines.sh <baseline_name> [env_name]"
    exit 1
fi

module load mamba || true
module load gcc/13.3.0 || true
module load cuda/12.6.2 || true
source activate "$ENV"

export CC=$(which gcc)
export CXX=$(which g++)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

cd "$PROJECT_ROOT"

echo "=== Baseline eval: $BASELINE  (env=$ENV) ==="
echo "Start: $(date)"

python eval/eval_baselines_unified.py \
    --baseline "$BASELINE" \
    --benchmarks vidore_v1 vidore_v2 vidore_v3

EXIT_CODE=$?
echo "Exit Code: $EXIT_CODE"
echo "End: $(date)"
exit $EXIT_CODE
