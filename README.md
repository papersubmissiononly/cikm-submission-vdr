# DistilVDR

Anonymous code release accompanying the CIKM 2026 submission
**"DistilVDR: A Compact End-to-End Visual Document Retriever
via Dual-Student Distillation."**

DistilVDR is a 524M-parameter end-to-end visual document retriever
distilled bilaterally from an 8B vision-language teacher
(Qwen3-VL-Embedding-8B) under a pure cosine alignment objective.
The document encoder pairs a visual transformer (InternViT-300M)
with a bidirectional text backbone (ModernBERT-base) and emits
a single 4096-d page vector. The query encoder is a text-only
DistilBERT-base. Retrieval is a single dot product.

This repository contains everything needed to reproduce all
training, ablation, evaluation, and efficiency results in the
paper. Model checkpoints are released separately via HuggingFace
(URL to appear in the camera-ready version); training data and
ViDoRe benchmarks come from public HuggingFace datasets.

---

## Repository layout

```
release/
|-- README.md             You are here.
|-- REPRODUCTION.md       Step-by-step reproduction guide.
|-- DATA.md               Data sources and how to obtain them.
|-- LICENSE               MIT license.
|-- requirements.txt      Python dependencies.
|-- models/               Doc + query encoder definitions.
|-- data/                 Data collection, dedup, teacher caching.
|-- training/             Train scripts (doc, query, joint refinement).
|-- eval/                 ViDoRe v1/v2/v3 + baseline reproduction.
|-- benchmarks/           Latency and throughput profiling.
|-- configs/              YAML configs for every paper experiment.
|   |-- doc/              Document-encoder training + ablations.
|   |-- query/            Query-encoder training + ablations.
|   `-- contrastive/      Stage-2 contrastive ablation configs.
`-- slurm/                Reference SLURM templates (H200).
```

---

## Quick start

1. **Create environment.**
   ```bash
   conda create -n distilvdr python=3.10
   conda activate distilvdr
   pip install -r requirements.txt
   ```

2. **Set paths.**
   ```bash
   export PROJECT_ROOT=/abs/path/to/this/repo
   export DATA_ROOT=/abs/path/to/training_data_root
   export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
   ```

3. **Prepare data (see `DATA.md` for sources).** Cache teacher
   embeddings, deduplicate against ViDoRe benchmarks, build the
   training mixture.

4. **Train.**
   ```bash
   torchrun --nproc_per_node=2 training/train_doc_only.py \
       --config configs/doc/canonical_4096d.yaml
   torchrun --nproc_per_node=2 training/train_query_only.py \
       --config configs/query/canonical_distilbert.yaml
   ```

5. **Evaluate.**
   ```bash
   python eval/eval_dual_student.py \
       --doc_checkpoint   outputs/doc_canonical_4096d/best \
       --query_checkpoint outputs/query_canonical_distilbert/best \
       --benchmarks vidore_v1 vidore_v2 vidore_v3
   ```

Full step-by-step instructions, including data preparation and
every paper-cited ablation, are in `REPRODUCTION.md`.

---

## Paper-to-code map

| Paper element                  | Where                                                              |
|--------------------------------|--------------------------------------------------------------------|
| Main result (Table 2)          | `configs/doc/canonical_4096d.yaml`, `configs/query/canonical_distilbert.yaml` |
| Efficiency (Table 3)           | `benchmarks/benchmark_efficiency.py`                               |
| Data-scale ablation (Table 4)  | `configs/doc/ablation_subset_{25,50,75}pct.yaml`                   |
| Tile ablation (Table 5)        | `configs/doc/ablation_tiles_{0,2,4}.yaml`                          |
| Output-dim ablation (Table 6)  | `configs/doc/ablation_dim_768d.yaml` + canonical                   |
| Contrastive ablation (Table 7) | `configs/contrastive/{align_only,infonce_*,kl_*}.yaml`             |
| Query-backbone ablation        | `configs/query/{canonical_distilbert,ablation_bertbase,ablation_modernbert}.yaml` |
| Loss-curve figure              | Train logs printed at the end of each `training/train_*.py` run    |

---

## Hardware

All paper numbers are reproduced on a single H200 (141 GB) per
GPU. Training the canonical doc encoder uses 2x H200 (data-parallel,
effective batch 256, ~40h wall-clock). The query encoder trains in
~6h on 2x H200. Single-GPU training is supported but slower.

For users without H100/H200, the training scripts also run on A100
80GB and V100 32GB with reduced batch size; see SLURM templates
under `slurm/`.

---

## License

MIT. See `LICENSE`.

This release is fully anonymous; no author identifiers are
contained in code, configs, comments, or commit history.
