"""Deduplicate domain supplement against all ViDoRe eval sets (V1/V2/V3).

Uses perceptual hash (phash) for exact and near-duplicate detection.
Ensures no training data leaks into evaluation.

Usage:
  python dedup_against_eval.py \
    --supplement_path data/domain_supplement/phase1_5000/ \
    --output_path data/domain_supplement/phase1_deduped/

  # Near-dedup (slower, Phase 2):
  python dedup_against_eval.py \
    --supplement_path data/domain_supplement/phase1_5000/ \
    --output_path data/domain_supplement/phase1_deduped/ \
    --near_dedup --hash_threshold 8
"""

import argparse
import hashlib
import json
import os
import time

import imagehash
from datasets import load_dataset, load_from_disk
from PIL import Image
from tqdm import tqdm

# V3 public datasets (8)
VIDORE_V3_DATASETS = [
    "vidore/vidore_v3_finance_en",
    "vidore/vidore_v3_finance_fr",
    "vidore/vidore_v3_computer_science",
    "vidore/vidore_v3_hr",
    "vidore/vidore_v3_energy",
    "vidore/vidore_v3_industrial",
    "vidore/vidore_v3_pharmaceuticals",
    "vidore/vidore_v3_physics",
]

# V1/V2 datasets
VIDORE_V1_DATASETS = [
    "vidore/docvqa_test_subsampled",
    "vidore/infovqa_test_subsampled",
    "vidore/tabfquad_test_subsampled",
    "vidore/arxivqa_test_subsampled",
    "vidore/tatdqa_test",
    "vidore/shiftproject_test",
    "vidore/syntheticDocQA_energy_test",
    "vidore/syntheticDocQA_government_reports_test",
    "vidore/syntheticDocQA_healthcare_industry_test",
    "vidore/syntheticDocQA_artificial_intelligence_test",
]

VIDORE_V2_DATASETS = [
    "vidore/esg_reports_v2",
    "vidore/biomedical_lectures_v2",
    "vidore/economics_reports_v2",
    "vidore/esg_reports_human_labeled_v2",
]

ALL_EVAL_DATASETS = VIDORE_V3_DATASETS + VIDORE_V1_DATASETS + VIDORE_V2_DATASETS


def build_eval_hash_set(eval_dataset_names, hash_size=16):
    """Build set of perceptual hashes from all eval datasets."""
    eval_hashes = set()

    for name in eval_dataset_names:
        print(f"  Loading eval set: {name}", flush=True)
        t0 = time.time()

        # Try V3 format first (corpus split)
        try:
            ds = load_dataset(name, "corpus", split="test")
            for item in tqdm(ds, desc=f"    Hashing {name.split('/')[-1]}"):
                if "image" in item and item["image"] is not None:
                    h = str(imagehash.phash(item["image"], hash_size=hash_size))
                    eval_hashes.add(h)
            print(f"    -> {len(ds)} images hashed in {time.time()-t0:.0f}s")
            continue
        except Exception:
            pass

        # Try V2 format (corpus split, different config name)
        try:
            ds = load_dataset(name, "corpus", split="train")
            for item in tqdm(ds, desc=f"    Hashing {name.split('/')[-1]}"):
                if "image" in item and item["image"] is not None:
                    h = str(imagehash.phash(item["image"], hash_size=hash_size))
                    eval_hashes.add(h)
            print(f"    -> {len(ds)} images hashed in {time.time()-t0:.0f}s")
            continue
        except Exception:
            pass

        # Try V1 format (flat test split with image column)
        try:
            ds = load_dataset(name, split="test")
            count = 0
            seen_md5 = set()
            for item in tqdm(ds, desc=f"    Hashing {name.split('/')[-1]}"):
                if "image" in item and item["image"] is not None:
                    img = item["image"]
                    # V1 may have duplicate images (multiple queries per page)
                    md5 = hashlib.md5(img.tobytes()).hexdigest()
                    if md5 in seen_md5:
                        continue
                    seen_md5.add(md5)
                    h = str(imagehash.phash(img, hash_size=hash_size))
                    eval_hashes.add(h)
                    count += 1
            print(f"    -> {count} unique images hashed in {time.time()-t0:.0f}s")
        except Exception as e:
            print(f"    Warning: Failed to load {name}: {e}")

    print(f"\nTotal eval hashes: {len(eval_hashes)}")
    return eval_hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--supplement_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--eval_datasets", nargs="+", default=None,
                        help="Override eval dataset list")
    parser.add_argument("--hash_threshold", type=int, default=8,
                        help="Hamming distance threshold for near-dedup")
    parser.add_argument("--near_dedup", action="store_true",
                        help="Enable hamming distance near-dedup (slower)")
    parser.add_argument("--save_eval_hashes", default=None,
                        help="Save eval hashes to file for reuse")
    parser.add_argument("--load_eval_hashes", default=None,
                        help="Load pre-computed eval hashes from file")
    args = parser.parse_args()

    # Build or load eval hash set
    if args.load_eval_hashes and os.path.exists(args.load_eval_hashes):
        print(f"Loading pre-computed eval hashes from {args.load_eval_hashes}")
        with open(args.load_eval_hashes) as f:
            eval_hashes = set(json.load(f))
        print(f"  Loaded {len(eval_hashes)} hashes")
    else:
        eval_names = args.eval_datasets or ALL_EVAL_DATASETS
        print(f"Building eval hash set from {len(eval_names)} datasets...")
        eval_hashes = build_eval_hash_set(eval_names)

        if args.save_eval_hashes:
            os.makedirs(os.path.dirname(args.save_eval_hashes) or ".", exist_ok=True)
            with open(args.save_eval_hashes, "w") as f:
                json.dump(list(eval_hashes), f)
            print(f"  Saved eval hashes to {args.save_eval_hashes}")

    # Load supplement dataset
    print(f"\nLoading supplement dataset from {args.supplement_path}")
    ds = load_from_disk(args.supplement_path)
    print(f"  {len(ds)} samples")

    # Dedup
    keep_indices = []
    removed = 0
    domain_removed = {}

    if args.near_dedup:
        print(f"Near-dedup with hamming threshold={args.hash_threshold}")
        eval_hash_objs = [imagehash.hex_to_hash(h) for h in eval_hashes]

        for i in tqdm(range(len(ds)), desc="Near-deduplicating"):
            item = ds[i]
            sample_hash = imagehash.hex_to_hash(item["phash"])
            is_dup = any((sample_hash - eh) < args.hash_threshold
                         for eh in eval_hash_objs)
            if not is_dup:
                keep_indices.append(i)
            else:
                removed += 1
                d = item.get("domain", "unknown")
                domain_removed[d] = domain_removed.get(d, 0) + 1
    else:
        print("Exact hash dedup")
        for i in tqdm(range(len(ds)), desc="Deduplicating"):
            item = ds[i]
            if item["phash"] not in eval_hashes:
                keep_indices.append(i)
            else:
                removed += 1
                d = item.get("domain", "unknown")
                domain_removed[d] = domain_removed.get(d, 0) + 1

    ds_clean = ds.select(keep_indices)
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    ds_clean.save_to_disk(args.output_path)

    print(f"\nRemoved {removed} duplicates. Kept {len(ds_clean)}/{len(ds)}.")
    if domain_removed:
        print(f"Removed per domain: {json.dumps(domain_removed, indent=2)}")

    # Save dedup stats
    stats = {
        "total_before": len(ds),
        "total_after": len(ds_clean),
        "removed": removed,
        "domain_removed": domain_removed,
        "near_dedup": args.near_dedup,
        "hash_threshold": args.hash_threshold if args.near_dedup else None,
    }
    stats_path = os.path.join(os.path.dirname(args.output_path), "dedup_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
