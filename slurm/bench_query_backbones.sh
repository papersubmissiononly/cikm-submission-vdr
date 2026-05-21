#!/bin/bash
#SBATCH --job-name=distilvdr_bench_q
#SBATCH --time=00:30:00
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128GB
#SBATCH --output=logs/bench_q_backbones_%j.out
#SBATCH --error=logs/bench_q_backbones_%j.err

# Latency / throughput micro-benchmark across query backbones (B=1, bf16).
#
# Usage:
#   sbatch slurm/bench_query_backbones.sh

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

echo "=== Query backbone latency benchmark ==="
echo "Start: $(date)"

python benchmarks/bench_query_backbones.py

EXIT_CODE=$?
echo "Exit: $EXIT_CODE"
echo "End: $(date)"
exit $EXIT_CODE
