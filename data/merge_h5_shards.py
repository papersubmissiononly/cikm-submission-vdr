"""Merge sharded H5 teacher embeddings into one file.

Usage:
  python merge_h5_shards.py \
    --shards cache/teacher_8b/vdr_mega2_shard_0.h5 cache/teacher_8b/vdr_mega2_shard_1.h5 cache/teacher_8b/vdr_mega2_shard_2.h5 \
    --output cache/teacher_8b/vdr_mega2_full.h5 \
    --total 1438763
"""

import argparse
import os
from datetime import datetime

import h5py
import numpy as np
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--total", type=int, required=True)
    args = parser.parse_args()

    EMBEDDING_DIM = 4096

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out = h5py.File(args.output, "w")
    doc_emb = out.create_dataset(
        "doc_emb", shape=(args.total, EMBEDDING_DIM),
        dtype="float16", chunks=(min(256, args.total), EMBEDDING_DIM),
    )
    status = out.create_dataset(
        "status", shape=(args.total,), dtype="uint8", fillvalue=0,
    )
    out.attrs["n_samples"] = args.total
    out.attrs["embedding_dim"] = EMBEDDING_DIM
    out.attrs["model_name"] = "Qwen/Qwen3-VL-Embedding-8B"
    out.attrs["created_at"] = datetime.now().isoformat()

    offset = 0
    for shard_path in args.shards:
        print(f"Reading {shard_path}...")
        with h5py.File(shard_path, "r") as sf:
            n = sf["doc_emb"].shape[0]
            start = sf.attrs.get("start_idx", offset)
            print(f"  {n} samples, start_idx={start}")

            # Copy in chunks to avoid memory issues
            chunk = 10000
            for i in tqdm(range(0, n, chunk), desc=f"  Copying"):
                end = min(i + chunk, n)
                doc_emb[start + i:start + end] = sf["doc_emb"][i:end]
                status[start + i:start + end] = sf["status"][i:end]

            offset = start + n

    out.flush()
    out.close()

    # Verify
    with h5py.File(args.output, "r") as f:
        n_ok = (f["status"][:] > 0).sum()
        print(f"\nMerged: {n_ok}/{args.total} valid embeddings")
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
