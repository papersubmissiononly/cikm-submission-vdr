#!/bin/bash
#SBATCH --job-name=distilvdr_q_vs_T
#SBATCH --time=04:00:00
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --output=logs/eval_q_vs_teacher_%x_%j.out
#SBATCH --error=logs/eval_q_vs_teacher_%x_%j.err

# Evaluate the STUDENT query encoder against the TEACHER doc embeddings
# (query-isolation ablation: measures how well the query tower has
# absorbed the teacher's text-side semantics).
#
# Usage:
#   sbatch slurm/eval_query_vs_teacher.sh outputs/query_canonical/best
#   sbatch slurm/eval_query_vs_teacher.sh outputs/query_canonical/best  outputs/q_vs_T.json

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
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

cd "$PROJECT_ROOT"

QUERY_CKPT=${1:-}
OUT=${2:-$(dirname "$QUERY_CKPT")/eval_q_vs_teacherD.json}

if [ -z "$QUERY_CKPT" ]; then
    echo "Usage: sbatch slurm/eval_query_vs_teacher.sh <query_checkpoint> [output_json]"
    exit 1
fi

echo "=== Query vs Teacher_D eval ==="
echo "Query:  $QUERY_CKPT"
echo "Output: $OUT"
echo "Start:  $(date)"

python eval/eval_query_vs_teacher_doc.py \
    --query_checkpoint "$QUERY_CKPT" \
    --benchmarks vidore_v1 vidore_v2 vidore_v3 \
    --output "$OUT"

EXIT_CODE=$?
echo "Exit Code: $EXIT_CODE"
echo "End: $(date)"
exit $EXIT_CODE
