# Reproduction Guide

End-to-end instructions to reproduce every quality, efficiency,
and ablation number reported in the DistilVDR paper.

The pipeline is: **data preparation -> teacher caching ->
training -> evaluation -> efficiency profiling.**

All commands assume `PROJECT_ROOT` and `DATA_ROOT` are exported
and that the `distilvdr` conda environment is active.

---

## 0. Environment

```bash
conda create -n distilvdr python=3.10
conda activate distilvdr
pip install -r requirements.txt

# (Recommended) Build flash-attn on a GPU node; CPU build is unsupported.
pip install flash-attn==2.7.3 --no-build-isolation

export PROJECT_ROOT=/abs/path/to/release
export DATA_ROOT=/abs/path/to/training_data_root
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
mkdir -p logs outputs checkpoints cache
```

Tested versions: PyTorch 2.5, CUDA 12.6, transformers 4.46,
flash-attn 2.7.3, datasets 3.x. Other recent versions should work.

---

## 1. Data preparation

The full training mixture is 1.20 M (image, query) pairs after
image-pHash deduplication against ViDoRe v1/v2/v3. See `DATA.md`
for the public HuggingFace sources of every component.

### 1.1 Base mixture (711K)

The four public datasets (VisRAG-Synthetic, VisRAG-InDomain,
ColPali-train, VDR-multilingual-train) are pulled directly via the
HuggingFace `datasets` API from inside the training script. No
manual download step is required, but you may pre-cache them:

```bash
python data/collect_domain_data.py --phase base --output_dir $DATA_ROOT/data/processed/train
```

The script writes an Arrow dataset with the standard schema
`(image, domain, source, source_id, lang, phash, visual_complexity)`.

### 1.2 Racineai supplement (454K, deduplicated)

```bash
python data/collect_from_vdr_mega2.py \
    --output_dir $PROJECT_ROOT/data/vdr_mega2_full
python data/dedup_against_eval.py \
    --input_dir  $PROJECT_ROOT/data/vdr_mega2_full \
    --output_dir $PROJECT_ROOT/data/vdr_mega2_full/deduped_against_711k
```

Deduplication uses perceptual hash against both the 711K base and
the ViDoRe corpora.

### 1.3 Finance supplement (31.7K)

```bash
python data/collect_finance_supplement.py \
    --output_dir $PROJECT_ROOT/data/phase7_finance_supplement
```

This pulls `sujet-ai/Sujet-Finance-Vision-10k` and
`DocReRank/FinHNQue-FinanceHardNegativeQueries`.

### 1.4 Query mixture (1.49M paired queries)

```bash
python data/build_combined_queries.py \
    --output_dir $PROJECT_ROOT/data/queries_combined_8b
```

This builds the paired query mixture used for the query encoder
(base 711K + multilingual translations via MarianMT).

---

## 2. Teacher embedding caching

Every training run consumes pre-cached 8B teacher embeddings.
Caching is one-time and reusable.

```bash
# Doc embeddings for the 711K base + supplements
python data/cache_teacher_embeddings.py \
    --side doc \
    --data_path  $DATA_ROOT/data/processed/train \
    --output_path $PROJECT_ROOT/cache/teacher_8b/teacher_8b_train.h5 \
    --batch_size 4

# Query embeddings (text-only, 1.49M paired queries)
python data/cache_teacher_embeddings.py \
    --side query \
    --data_path  $PROJECT_ROOT/data/queries_combined_8b \
    --output_path $PROJECT_ROOT/cache/teacher_8b/queries_combined_8b.h5 \
    --batch_size 64

# ViDoRe v1/v2/v3 corpus + query caches (for evaluation)
python data/cache_teacher_embeddings.py \
    --side benchmark \
    --output_dir $PROJECT_ROOT/cache/teacher_8b/eval/
```

Total cache size: ~30 GB doc + ~5 GB query + ~3 GB benchmark.

The teacher (Qwen3-VL-Embedding-8B) is loaded from the public
HuggingFace model card; no proprietary weights are required.

---

## 3. Training

### 3.1 Canonical models (Table 2 / Section 4.2)

```bash
# Doc encoder: InternViT-300M + ModernBERT-base, 4096-d output
torchrun --nproc_per_node=2 training/train_doc_only.py \
    --config configs/doc/canonical_4096d.yaml

# Query encoder: DistilBERT-base, 4096-d output
torchrun --nproc_per_node=2 training/train_query_only.py \
    --config configs/query/canonical_distilbert.yaml
```

Output dirs:
- `outputs/doc_canonical_4096d/best/doc_model.pt`
- `outputs/query_canonical_distilbert/best/query_model.pt`

### 3.2 Ablations (Section 4.4)

Each ablation reuses the canonical recipe and overrides one
variable. All configs are paper-cited 1:1.

**Training-data scale (Table 4).** Doc encoder retrained on
uniformly subsampled mixtures.
```bash
for frac in 25 50 75; do
    torchrun --nproc_per_node=2 training/train_doc_only.py \
        --config configs/doc/ablation_subset_${frac}pct.yaml
done
```

**Training-time visual tiling (Table 5).** Doc encoder retrained
with different max-tile budgets.
```bash
for t in 0 2 4; do
    torchrun --nproc_per_node=2 training/train_doc_only.py \
        --config configs/doc/ablation_tiles_${t}.yaml
done
```

**Output dimensionality (Table 6).** Doc encoder retrained against
teacher target truncated to first 768 dims.
```bash
torchrun --nproc_per_node=2 training/train_doc_only.py \
    --config configs/doc/ablation_dim_768d.yaml
```

**Contrastive supervision (Table 7).** Stage-2 joint refinement
from the 768-d sibling checkpoint. Download or train the 768-d
sibling first (it is the output of `ablation_dim_768d.yaml`), then:
```bash
for cfg in align_only infonce_0.5 infonce_1.0 infonce_2.0 \
           kl_0.5 kl_1.0 kl_2.0; do
    torchrun --nproc_per_node=2 training/train_dual_student.py \
        --config configs/contrastive/${cfg}.yaml
done
```

**Query encoder backbone.** Query encoder retrained on BERT-base
and ModernBERT-base under the canonical recipe.
```bash
torchrun --nproc_per_node=2 training/train_query_only.py \
    --config configs/query/ablation_bertbase.yaml
torchrun --nproc_per_node=2 training/train_query_only.py \
    --config configs/query/ablation_modernbert.yaml
```

### 3.3 SLURM templates

Reference SLURM scripts for an H200 cluster are under `slurm/`.
Each accepts the YAML config as its only argument:
```bash
sbatch slurm/train_doc.sh   configs/doc/canonical_4096d.yaml
sbatch slurm/train_query.sh configs/query/canonical_distilbert.yaml
```
Adapt the `#SBATCH` directives (account, partition, walltime) to
your cluster.

---

## 4. Evaluation

All eval scripts share the same ViDoRe v1/v2/v3 driver and load
benchmark corpora directly from HuggingFace.

### 4.1 End-to-end retrieval quality (Table 2)

```bash
python eval/eval_dual_student.py \
    --doc_checkpoint   outputs/doc_canonical_4096d/best \
    --query_checkpoint outputs/query_canonical_distilbert/best \
    --benchmarks vidore_v1 vidore_v2 vidore_v3 \
    --output_dir outputs/eval/canonical
```

### 4.2 Doc-side isolation (Table 6, gap decomposition)

```bash
python eval/eval_doc_postproc.py \
    --doc_checkpoint outputs/doc_canonical_4096d/best \
    --transform none --max_tiles 6 \
    --output_dir outputs/eval/doc_canonical
```

For the 768-d sibling row of Table 6, point at the
`ablation_dim_768d` checkpoint and pass `--transform truncate`.

### 4.3 Query-side isolation (query backbone ablation)

```bash
python eval/eval_query_vs_teacher_doc.py \
    --query_checkpoint outputs/query_canonical_distilbert/best \
    --query_backbone   distilbert/distilbert-base-uncased \
    --embed_dim 4096 --eval_dims 4096
```

Swap `--query_backbone` and `--query_checkpoint` for the BERT-base
and ModernBERT-base variants.

### 4.4 Baseline reproduction (Table 2 baseline rows)

```bash
python eval/eval_baselines_unified.py \
    --models colsmol_500m sauerkraut colpali tomoro_4b tomoro_8b \
             colnomic_7b qwen3_vl_2b qwen3_vl_8b \
             modernvbert bimodernvbert siglip2 \
    --benchmarks vidore_v1 vidore_v2 vidore_v3 \
    --output_dir outputs/eval/baselines
```

All baselines are loaded from their official HuggingFace releases
and run under the unified evaluation protocol (Section 4.1 of the
paper).

---

## 5. Efficiency profiling (Table 3)

### 5.1 Query encoding latency (single GPU, bf16, B=1)

```bash
python benchmarks/bench_query_backbones.py
```

Produces `outputs/query_backbone_latency.json` with mean / p50 /
p99 query-side latency for each backbone.

### 5.2 Full efficiency table (Table 3)

```bash
python benchmarks/benchmark_efficiency.py --model distilvdr_paper
```

Profiles query latency, doc throughput, peak VRAM, index size, and
single-thread CPU scoring across DistilVDR and all baselines on a
single H200.

---

## 6. Expected wall-clock and outputs

| Step                                        | Wall-clock (2x H200)  | Output                                            |
|---------------------------------------------|-----------------------|---------------------------------------------------|
| Teacher caching (training mixture)          | 18 h                  | `cache/teacher_8b/*.h5`                           |
| Doc encoder training (canonical 4096-d)     | 40 h                  | `outputs/doc_canonical_4096d/`                    |
| Doc encoder training (768-d sibling)        | 24 h                  | `outputs/doc_ablation_dim_768d/`                  |
| Query encoder training (canonical)          | 6 h                   | `outputs/query_canonical_distilbert/`             |
| Per data-scale ablation                     | 10-30 h               | `outputs/doc_ablation_subset_*/`                  |
| Per tile-budget ablation                    | 18-40 h               | `outputs/doc_ablation_tiles_*/`                   |
| Stage-2 contrastive ablation (per config)   | 6 h                   | `outputs/contrastive_*/`                          |
| End-to-end ViDoRe eval                      | 30 min                | `outputs/eval/*/eval_results.json`                |
| Baseline reproduction (all 11 baselines)    | 4 h                   | `outputs/eval/baselines/`                         |
| Efficiency profiling (full table)           | 1 h                   | `outputs/efficiency/`                             |

Total reproduction wall-clock: ~10 days on 2x H200.

---

## 7. Troubleshooting

**flash-attn install fails on a login node.** Build inside a GPU
allocation; see `slurm/install_flash_attn.sh`.

**OOM during doc training.** Reduce `batch_size` in the YAML and
proportionally raise `grad_accum`. The canonical effective batch
is 256.

**Mismatched dtype in attention.** Some attention backends require
parameters in bf16. The training and benchmark scripts cast the
model to bf16 explicitly and additionally wrap the forward pass in
`torch.autocast(dtype=bfloat16)` as a safety net.

**Different ViDoRe v3 numbers.** ViDoRe v3 is still updated upstream;
pin to the dataset revision listed in `DATA.md`.
