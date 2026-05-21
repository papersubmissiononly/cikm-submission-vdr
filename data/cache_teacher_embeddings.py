"""Cache 8B teacher doc embeddings for domain supplement images.

Uses Qwen3-VL-Embedding-8B to generate 4096d doc embeddings.
Stores as HDF5 (float16) for consistency with existing teacher embedding cache.

Usage (GPU job):
  python cache_teacher_embeddings.py \
    --data_path data/domain_supplement/phase1_deduped/ \
    --output_path cache/teacher_8b/domain_supplement_phase1.h5 \
    --batch_size 4
"""

import argparse
import os
import sys
import time
from datetime import datetime

import h5py
import numpy as np
import torch
from datasets import load_from_disk
from tqdm import tqdm

EMBEDDING_DIM = 4096
MODEL_NAME = "Qwen/Qwen3-VL-Embedding-8B"


def load_teacher(model_name=MODEL_NAME, attn_impl="flash_attention_2"):
    """Load 8B teacher using official Qwen3VLEmbedder."""
    from huggingface_hub import snapshot_download
    local_dir = snapshot_download(model_name)
    sys.path.insert(0, local_dir)
    from scripts.qwen3_vl_embedding import Qwen3VLEmbedder

    print(f"  Loading Teacher: {model_name} (attn={attn_impl})", flush=True)
    t0 = time.time()
    model = Qwen3VLEmbedder(
        model_name_or_path=model_name,
        torch_dtype=torch.float16,
        attn_implementation=attn_impl,
    )
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)
    return model


@torch.no_grad()
def encode_batch(model, images):
    """Encode batch of PIL images -> (B, 4096) doc embeddings."""
    # Doc encoding: no instruction needed (default "Represent the user's input.")
    inputs = [{"image": img} for img in images]
    embs = model.process(inputs)
    return embs.cpu().numpy().astype(np.float16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True,
                        help="Path to Arrow dataset with domain supplement images")
    parser.add_argument("--output_path", required=True,
                        help="Output HDF5 path for teacher embeddings")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--start_idx", type=int, default=0,
                        help="Start index (for sharded encoding)")
    parser.add_argument("--end_idx", type=int, default=-1,
                        help="End index (-1 = all)")
    args = parser.parse_args()

    # Load dataset
    print(f"Loading dataset from {args.data_path}", flush=True)
    ds = load_from_disk(args.data_path)
    n_total = len(ds)
    print(f"  {n_total} images")

    start = args.start_idx
    end = args.end_idx if args.end_idx > 0 else n_total
    end = min(end, n_total)
    n_samples = end - start
    print(f"  Encoding range [{start}, {end}) = {n_samples} samples")

    # Load teacher
    model = load_teacher()

    # Create output HDF5
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    h5f = h5py.File(args.output_path, "w")
    doc_emb = h5f.create_dataset(
        "doc_emb", shape=(n_samples, EMBEDDING_DIM),
        dtype="float16", chunks=(min(256, n_samples), EMBEDDING_DIM),
    )
    status = h5f.create_dataset(
        "status", shape=(n_samples,), dtype="uint8", fillvalue=0,
    )
    h5f.attrs["n_samples"] = n_samples
    h5f.attrs["embedding_dim"] = EMBEDDING_DIM
    h5f.attrs["model_name"] = MODEL_NAME
    h5f.attrs["created_at"] = datetime.now().isoformat()
    h5f.attrs["start_idx"] = start
    h5f.attrs["end_idx"] = end

    # Encode
    errors = []
    t0 = time.time()
    for i in tqdm(range(0, n_samples, args.batch_size), desc="Encoding"):
        batch_end = min(i + args.batch_size, n_samples)
        images = []
        valid_local = []

        for j in range(i, batch_end):
            global_idx = start + j
            try:
                img = ds[global_idx]["image"]
                if img is None:
                    raise ValueError("Image is None")
                if img.mode != "RGB":
                    img = img.convert("RGB")
                images.append(img)
                valid_local.append(j)
            except Exception as e:
                errors.append((global_idx, str(e)))
                status[j] = 2  # error

        if not images:
            continue

        try:
            embs = encode_batch(model, images)
            for k, local_idx in enumerate(valid_local):
                doc_emb[local_idx] = embs[k]
                status[local_idx] = 1  # success
        except Exception as e:
            for local_idx in valid_local:
                errors.append((start + local_idx, f"Batch error: {e}"))
                status[local_idx] = 2
            print(f"  BATCH ERROR at {i}: {e}", flush=True)
            torch.cuda.empty_cache()

        if (i // args.batch_size) % 50 == 0:
            h5f.flush()

    h5f.flush()
    h5f.close()

    done = n_samples - len(errors)
    elapsed = time.time() - t0
    print(f"\nDone! {done}/{n_samples} encoded in {elapsed:.0f}s, {len(errors)} errors.")
    print(f"Speed: {done / max(elapsed, 1):.1f} img/s")
    print(f"Saved to {args.output_path}")

    if errors:
        print(f"Errors (first 10):")
        for idx, msg in errors[:10]:
            print(f"  [{idx}] {msg}")


if __name__ == "__main__":
    main()
