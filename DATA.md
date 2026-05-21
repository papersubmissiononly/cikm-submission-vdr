# Data Sources

All training data and evaluation benchmarks are public HuggingFace
datasets. No proprietary or non-public data is used. The full
mixture is 1.20 M (image, query) pairs after image-pHash
deduplication against ViDoRe v1/v2/v3.

This document lists every source, its HuggingFace identifier, and
the row count contributed to the final training mixture.

---

## 1. Training data

### 1.1 Base mixture (711K, no deduplication needed)

| Source                                              | Samples | Used in            |
|-----------------------------------------------------|---------|--------------------|
| `openbmb/VisRAG-Ret-Train-Synthetic-data`           | 234,322 | doc + query        |
| `openbmb/VisRAG-Ret-Train-In-domain-data`           |  94,237 | doc + query        |
| `vidore/colpali_train_set`                          | 109,438 | doc + query        |
| `llamaindex/vdr-multilingual-train`                 | 275,128 | doc + query        |
| **Total**                                           | **711K**|                    |

These four sources were assembled by prior work and are reused as
the canonical 711K base mixture. They are mutually deduplicated by
image perceptual hash.

### 1.2 Racineai supplement (454K after deduplication)

Pulled by `data/collect_from_vdr_mega2.py` and deduplicated by
`data/dedup_against_eval.py`:

| Source                                                         |
|----------------------------------------------------------------|
| `racineai/VDR_Military`                                        |
| `racineai/VDR_Energy`                                          |
| `racineai/VDR_Quantum`                                         |
| `racineai/VDR_ibm-research_REAL-MM-RAG`                        |
| `racineai/VDR_Cooking_Recipes`                                 |
| `racineai/VDR_Geotechnie`                                      |
| `racineai/VDR_Nuclear`                                         |
| `racineai/VDR_2_vdr-visRAG-colpali`                            |
| `racineai/VDR_Renewable_Regulation`                            |
| `racineai/VDR_Quantum_Circuit_Papers`                          |
| `racineai/VDR_Hydrogen`                                        |
| `racineai/VDR_History_Geography`                               |
| `racineai/VDR_Energy_Arabic`                                   |
| `racineai/VDR_CATIE-AQ_XMRec`                                  |
| **Total after dedup against base + ViDoRe**                    | **454K** |

### 1.3 Finance supplement (31.7K)

| Source                                            | Samples |
|---------------------------------------------------|---------|
| `sujet-ai/Sujet-Finance-Vision-10k`               |  9,830  |
| `DocReRank/FinHNQue-FinanceHardNegativeQueries`   | 21,896  |
| **Total**                                         | **31.7K** |

### 1.4 Final training mixture

| Component             | Samples       |
|-----------------------|---------------|
| Base mixture          | 711K          |
| Racineai supplement   | 454K          |
| Finance supplement    |  31.7K        |
| **Total (doc-side)**  | **~1.20M**    |

### 1.5 Query mixture (1.49M paired queries)

The query encoder is trained on a 1.49M paired query mixture
constructed by `data/build_combined_queries.py`. It comprises:
- The 711K base mixture's original query column (English plus the
  multilingual subset of `llamaindex/vdr-multilingual-train`).
- A MarianMT-translated cross-lingual augmentation of the 711K base
  queries into French, Spanish, German, Italian, and Portuguese.

No image data is needed for the query encoder, since training
consumes cached teacher query embeddings.

---

## 2. Evaluation benchmarks

ViDoRe v1, v2, and v3 are loaded directly from HuggingFace by the
evaluation scripts. We pin to the dataset revisions used to produce
the paper numbers:

| Benchmark    | HuggingFace prefix              | # corpora |
|--------------|---------------------------------|-----------|
| ViDoRe v1    | `vidore/*_test_subsampled` and `vidore/*_test` | 10 |
| ViDoRe v2    | `vidore/*_v2`                                  |  4 |
| ViDoRe v3    | `vidore/vidore_v3_*`                           |  8 |

Per-dataset HuggingFace identifiers are listed in
`eval/eval_query_vs_teacher_doc.py` (constants `VIDORE_V1`,
`VIDORE_V2`, `VIDORE_V3`).

If upstream ViDoRe v3 is updated, pin the dataset revision via the
`datasets` API to reproduce paper numbers exactly.

---

## 3. Teacher model

The teacher is the public **`Qwen/Qwen3-VL-Embedding-8B`** model.
Loaded from HuggingFace by `data/cache_teacher_embeddings.py`. No
proprietary weights are required.

We use the model's official `Qwen3VLEmbedder` interface, with
`attn_implementation="flash_attention_2"` and `torch_dtype=float16`.

Teacher query embeddings use the recommended query instruction
prefix:

```
"Find a document image that matches the given query."
```

Teacher document embeddings use the default instruction
("Represent the user's input.").

---

## 4. Deduplication policy

All supplement data is deduplicated **against both the 711K base
mixture and ViDoRe v1/v2/v3** using image perceptual hash
(`imagehash.phash`, distance threshold 4). `data/dedup_against_eval.py`
implements this; the script is rerun automatically by the supplement
collection scripts.

Dedup ensures zero overlap between training pages and any ViDoRe
test page, which is required for valid retrieval evaluation.

---

## 5. Storage footprint

| Artefact                                          | Size     |
|---------------------------------------------------|----------|
| Raw image data (1.20M pages)                      | ~280 GB  |
| Teacher doc embeddings (4096-d, fp16, 1.20M)      | ~9.8 GB  |
| Teacher query embeddings (4096-d, fp16, 1.49M)    | ~12.2 GB |
| ViDoRe evaluation caches (corpus + query)         | ~3 GB    |
| Training checkpoints (per run, fp32)              | 2-4 GB   |

Total disk for a full reproduction: ~320 GB.
