#!/bin/bash
#SBATCH --job-name=distilvdr_doc_eval
#SBATCH --time=06:00:00
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128GB
#SBATCH --output=logs/eval_doc_tiled_%x_%j.out
#SBATCH --error=logs/eval_doc_tiled_%x_%j.err

# Evaluate a doc-encoder checkpoint with dynamic tiling on ViDoRe v1/v2/v3.
# The query encoder defaults to the canonical DistilBERT student.
#
# Usage:
#   sbatch slurm/eval_doc_tiled.sh outputs/doc_canonical/best 6
#   sbatch slurm/eval_doc_tiled.sh outputs/doc_canonical/best 6 outputs/doc_canonical/eval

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

DOC_CKPT=${1:-}
MAX_TILES=${2:-6}
QUERY_CKPT=${3:-${QUERY_CHECKPOINT:-outputs/query_canonical/best}}
OUT_DIR=${4:-$(dirname "$DOC_CKPT")/eval_tiled_max${MAX_TILES}}

if [ -z "$DOC_CKPT" ]; then
    echo "Usage: sbatch slurm/eval_doc_tiled.sh <doc_checkpoint_dir> [max_tiles] [query_checkpoint] [output_dir]"
    exit 1
fi

echo "=== Doc tiled eval ==="
echo "Doc checkpoint:   $DOC_CKPT"
echo "Query checkpoint: $QUERY_CKPT"
echo "Max tiles:        $MAX_TILES"
echo "Output dir:       $OUT_DIR"
echo "Start: $(date)"

python eval/eval_doc_tiled.py \
    --doc_checkpoint "$DOC_CKPT" \
    --query_checkpoint "$QUERY_CKPT" \
    --benchmarks vidore_v1 vidore_v2 vidore_v3 \
    --max_tiles $MAX_TILES \
    --output_dir "$OUT_DIR"

EXIT_CODE=$?
echo "Exit Code: $EXIT_CODE"
echo "End: $(date)"
exit $EXIT_CODE
