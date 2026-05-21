"""Collect domain-specific doc page images from HuggingFace datasets.

Phase 1: ~500 samples per domain, ~7K total (10 domains + optional docmatix general).
Saves as HuggingFace Arrow dataset with schema:
  image (PIL), domain, source, source_id, lang, phash, visual_complexity

Usage:
  python collect_domain_data.py --phase phase1 --output_dir data/domain_supplement/
  python collect_domain_data.py --phase phase1 --domains finance_en pharma  # subset
"""

import argparse
import json
import os
import random
import time

import cv2
import imagehash
import numpy as np
from datasets import Dataset, Features, Image, Value, load_dataset
from PIL import Image as PILImage
from tqdm import tqdm


# ============================================================================
# Visual Complexity Filter
# ============================================================================

def visual_complexity_score(pil_image):
    """Compute visual complexity: high = tables/charts/figures, low = plain text."""
    img = np.array(pil_image.convert("L"))
    edges = cv2.Canny(img, 50, 150)
    edge_density = edges.mean() / 255.0

    h, w = img.shape
    step_h, step_w = max(1, h // 4), max(1, w // 4)
    blocks = [img[i:i+step_h, j:j+step_w]
              for i in range(0, h, step_h) for j in range(0, w, step_w)]
    block_vars = [b.var() for b in blocks if b.size > 0]
    spatial_var = np.std(block_vars) if block_vars else 0

    return edge_density * 0.6 + (spatial_var / 1000) * 0.4


def compute_phash(img, hash_size=16):
    return str(imagehash.phash(img, hash_size=hash_size))


# ============================================================================
# Domain Source Configuration
# ============================================================================

DOMAIN_SOURCES = {
    "finance_en": {
        "hf_path": "sujet-ai/Sujet-Finance-Vision-10k",
        "image_col": "encoded_image",  # base64-encoded JPEG
        "image_format": "base64",
        "sample_n": {"phase1": 500, "phase2": 20000},
        "lang": "en",
        "collector": "simple",
    },
    "finance_fr": {
        # FinePDFs has no page images → use Docmatix with French finance keywords
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["finance", "bilan", "rapport annuel", "chiffre d'affaires",
                     "bénéfice", "actionnaire", "exercice", "comptabilité",
                     "résultat net", "trésorerie"],
        "sample_n": {"phase1": 500, "phase2": 15000},
        "lang": "fr",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.04,
    },
    "pharma": {
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["biomedical", "pharmaceutical", "clinical", "drug", "FDA", "medical"],
        "sample_n": {"phase1": 500, "phase2": 15000},
        "lang": "en",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.05,
    },
    "hr_legal": {
        # FinePDFs has no page images → use Docmatix with HR/legal keywords
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["employment", "labour", "workforce", "human resources",
                     "staff regulations", "working conditions", "policy",
                     "government", "regulation", "compliance", "directive"],
        "sample_n": {"phase1": 500, "phase2": 15000},
        "lang": "en",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.04,
    },
    "industrial": {
        # FinePDFs has no page images → use Docmatix with technical/industrial keywords
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["technical manual", "maintenance", "aircraft", "technical order",
                     "procedure", "schematic", "engineering", "specification",
                     "assembly", "inspection", "manufacturing"],
        "sample_n": {"phase1": 500, "phase2": 10000},
        "lang": "en",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.05,
    },
    "physics_fr": {
        # FinePDFs has no page images → use Docmatix with French physics keywords
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["physique", "équation", "mécanique", "thermodynamique",
                     "électromagnétisme", "optique", "force", "physics",
                     "equation", "thermodynamics", "quantum"],
        "sample_n": {"phase1": 500, "phase2": 10000},
        "lang": "fr",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.04,
    },
    "energy_fr": {
        # FinePDFs has no page images → use Docmatix with French energy keywords
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["énergie", "électricité", "renouvelable", "nucléaire",
                     "réseau électrique", "energy", "electricity",
                     "renewable", "power plant", "grid"],
        "sample_n": {"phase1": 500, "phase2": 10000},
        "lang": "fr",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.04,
    },
    "nuclear": {
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["nuclear", "reactor", "radiation", "NRC", "safety analysis",
                     "containment", "fission", "radioactive", "dosimetry"],
        "sample_n": {"phase1": 500, "phase2": 10000},
        "lang": "en",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.05,
    },
    "telecom": {
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["network", "telecom", "5G", "wireless", "protocol",
                     "router", "3GPP", "spectrum", "bandwidth"],
        "sample_n": {"phase1": 500, "phase2": 10000},
        "lang": "en",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.05,
    },
    "table_heavy": {
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "keywords": ["table", "revenue", "total", "budget", "quarterly"],
        "sample_n": {"phase1": 500, "phase2": 15000},
        "lang": "en",
        "collector": "docmatix_keyword",
        "visual_complexity_threshold": 0.08,
    },
    "docmatix_general": {
        "hf_path": "HuggingFaceM4/Docmatix",
        "image_col": "images",
        "sample_n": {"phase1": 2000, "phase2": 200000},
        "lang": "en",
        "collector": "docmatix_random",
        "visual_complexity_threshold": 0.03,
    },
}


# ============================================================================
# Collectors
# ============================================================================

def _decode_image(raw, fmt):
    """Decode image from raw data. Supports PIL Image or base64 string."""
    if fmt == "base64":
        import base64
        from io import BytesIO
        img_bytes = base64.b64decode(raw)
        return PILImage.open(BytesIO(img_bytes))
    return raw  # already PIL Image


def collect_simple(config, phase):
    """Direct sampling (e.g. Sujet-Finance, single image per row)."""
    ds = load_dataset(config["hf_path"], split="train", streaming=True)
    samples = []
    target_n = config["sample_n"][phase]
    seen_hashes = set()
    img_format = config.get("image_format", "pil")

    for item in tqdm(ds, desc=f"  Collecting (simple)", total=target_n):
        img = _decode_image(item[config["image_col"]], img_format)
        if img.mode != "RGB":
            img = img.convert("RGB")

        ph = compute_phash(img)
        if ph in seen_hashes:
            continue
        seen_hashes.add(ph)

        samples.append({
            "image": img,
            "source_id": f"{config['hf_path'].split('/')[-1]}_{len(samples)}",
            "phash": ph,
            "visual_complexity": visual_complexity_score(img),
        })
        if len(samples) >= target_n:
            break

    return samples


def collect_docmatix_keyword(config, phase):
    """From Docmatix: keyword filter + visual complexity filter."""
    ds = load_dataset(config["hf_path"], "images", split="train", streaming=True)
    samples = []
    target_n = config["sample_n"][phase]
    keywords = [k.lower() for k in config.get("keywords", [])]
    vc_threshold = config.get("visual_complexity_threshold", 0.0)
    seen_hashes = set()
    scanned = 0

    for item in tqdm(ds, desc=f"  Collecting (docmatix kw)"):
        scanned += 1
        texts = item.get("texts", [])
        # Docmatix texts are list of dicts: [{"user": ..., "assistant": ..., "source": ...}]
        if texts and isinstance(texts[0], dict):
            text_concat = " ".join(
                t.get("user", "") + " " + t.get("assistant", "") for t in texts
            ).lower()
        elif texts:
            text_concat = " ".join(str(t) for t in texts).lower()
        else:
            text_concat = ""
        if not any(kw in text_concat for kw in keywords):
            continue

        images = item.get(config["image_col"], [])
        if not images:
            continue

        # Take first page image from the document
        img = images[0]
        if img.mode != "RGB":
            img = img.convert("RGB")

        vc = visual_complexity_score(img)
        if vc < vc_threshold:
            continue

        ph = compute_phash(img)
        if ph in seen_hashes:
            continue
        seen_hashes.add(ph)

        samples.append({
            "image": img,
            "source_id": f"docmatix_{item.get('id', len(samples))}",
            "phash": ph,
            "visual_complexity": vc,
        })
        if len(samples) >= target_n:
            break

        if scanned % 10000 == 0:
            print(f"    Scanned {scanned}, collected {len(samples)}/{target_n}", flush=True)

    return samples


def collect_docmatix_random(config, phase):
    """From Docmatix: random sampling + visual complexity filter."""
    ds = load_dataset(config["hf_path"], "images", split="train", streaming=True)
    samples = []
    target_n = config["sample_n"][phase]
    vc_threshold = config.get("visual_complexity_threshold", 0.0)
    seen_hashes = set()
    scanned = 0

    for item in tqdm(ds, desc=f"  Collecting (docmatix random)"):
        scanned += 1
        images = item.get(config["image_col"], [])
        if not images:
            continue

        img = images[0]
        if img.mode != "RGB":
            img = img.convert("RGB")

        vc = visual_complexity_score(img)
        if vc < vc_threshold:
            continue

        ph = compute_phash(img)
        if ph in seen_hashes:
            continue
        seen_hashes.add(ph)

        samples.append({
            "image": img,
            "source_id": f"docmatix_gen_{item.get('id', len(samples))}",
            "phash": ph,
            "visual_complexity": vc,
        })
        if len(samples) >= target_n:
            break

        if scanned % 10000 == 0:
            print(f"    Scanned {scanned}, collected {len(samples)}/{target_n}", flush=True)

    return samples


# ============================================================================
# Oracle collector: sample from V3 public corpus (experiment D)
# ============================================================================

def collect_v3_oracle(phase, sample_per_domain=600):
    """Sample pages from V3 public corpus for oracle upper bound experiment.

    Excludes pages that are relevant to any query (to avoid trivial leakage).
    """
    V3_DATASETS = {
        "finance_en": "vidore/vidore_v3_finance_en",
        "finance_fr": "vidore/vidore_v3_finance_fr",
        "cs": "vidore/vidore_v3_computer_science",
        "hr": "vidore/vidore_v3_hr",
        "energy": "vidore/vidore_v3_energy",
        "industrial": "vidore/vidore_v3_industrial",
        "pharma": "vidore/vidore_v3_pharmaceuticals",
        "physics": "vidore/vidore_v3_physics",
    }

    all_samples = []
    for domain, hf_path in V3_DATASETS.items():
        print(f"  [oracle] Loading {domain} from {hf_path}...")
        try:
            corpus = load_dataset(hf_path, "corpus", split="test")
            qrels = load_dataset(hf_path, "qrels", split="test")

            # Find relevant corpus IDs to exclude
            relevant_cids = set()
            for r in qrels:
                cid_key = "corpus_id" if "corpus_id" in r else "corpus-id"
                if r.get("score", 0) > 0:
                    relevant_cids.add(str(r[cid_key]))

            # Collect non-relevant pages
            candidates = []
            cid_key = "corpus_id" if "corpus_id" in corpus.column_names else "corpus-id"
            for i in range(len(corpus)):
                cid = str(corpus[i][cid_key])
                if cid not in relevant_cids:
                    candidates.append(i)

            # Random sample
            random.seed(42)
            n_sample = min(sample_per_domain, len(candidates))
            selected = random.sample(candidates, n_sample)

            for idx in selected:
                item = corpus[idx]
                img = item["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                ph = compute_phash(img)
                vc = visual_complexity_score(img)

                all_samples.append({
                    "image": img,
                    "domain": f"v3_{domain}",
                    "source": hf_path,
                    "source_id": f"v3oracle_{domain}_{idx}",
                    "lang": "fr" if domain in ("finance_fr", "energy", "physics") else "en",
                    "phash": ph,
                    "visual_complexity": vc,
                })

            print(f"    Collected {n_sample} from {domain} "
                  f"(excluded {len(relevant_cids)} relevant pages)")
        except Exception as e:
            print(f"    Warning: Failed to load {hf_path}: {e}")

    return all_samples


# ============================================================================
# Main
# ============================================================================

COLLECTORS = {
    "simple": collect_simple,
    "docmatix_keyword": collect_docmatix_keyword,
    "docmatix_random": collect_docmatix_random,
}


def collect_docmatix_multi_domain(domains_configs, phase, include_random=False,
                                   output_dir=None, flush_every=500):
    """Single-pass Docmatix streaming: match multiple keyword domains simultaneously.

    For large-scale collection (Phase 2), writes shards to disk every `flush_every`
    samples per domain to avoid OOM. Returns (samples_or_none, stats).
    If output_dir is set, samples are flushed to disk and None is returned.
    """
    print(f"\n{'='*60}")
    print(f"Multi-domain Docmatix collection ({len(domains_configs)} domains)")
    print(f"{'='*60}")

    # Build keyword→domain mapping
    domain_keywords = {}
    domain_targets = {}
    domain_vc_thresholds = {}
    domain_langs = {}
    domain_samples = {}   # domain -> [samples] (buffer)
    domain_hashes = {}
    domain_counts = {}    # domain -> total written + buffered
    domain_shard_idx = {} # domain -> shard counter

    for domain, config in domains_configs.items():
        kws = [k.lower() for k in config.get("keywords", [])]
        domain_keywords[domain] = kws
        domain_targets[domain] = config["sample_n"][phase]
        domain_vc_thresholds[domain] = config.get("visual_complexity_threshold", 0.0)
        domain_langs[domain] = config.get("lang", "en")
        domain_samples[domain] = []
        domain_hashes[domain] = set()
        domain_counts[domain] = 0
        domain_shard_idx[domain] = 0
        print(f"  {domain}: target={domain_targets[domain]}, "
              f"keywords={len(kws)}, vc_thresh={domain_vc_thresholds[domain]}")

    # Random domain (no keywords)
    random_target = 0
    random_vc_thresh = 0.0
    if include_random and "docmatix_general" in domains_configs:
        cfg = domains_configs["docmatix_general"]
        random_target = cfg["sample_n"][phase]
        random_vc_thresh = cfg.get("visual_complexity_threshold", 0.03)
        print(f"  docmatix_general (random): target={random_target}, vc_thresh={random_vc_thresh}")

    # Disk flushing for large collections
    use_disk = output_dir is not None
    shard_dir = None
    if use_disk:
        shard_dir = os.path.join(output_dir, "_docmatix_shards")
        os.makedirs(shard_dir, exist_ok=True)
        print(f"  Disk mode: flushing every {flush_every} samples to {shard_dir}")

    def _flush_domain(domain):
        """Write buffered samples to a shard file and clear buffer."""
        if not domain_samples[domain]:
            return
        if use_disk:
            shard_path = os.path.join(shard_dir, f"{domain}_{domain_shard_idx[domain]:04d}")
            ds_shard = Dataset.from_list(domain_samples[domain])
            ds_shard.save_to_disk(shard_path)
            domain_shard_idx[domain] += 1
        domain_counts[domain] += len(domain_samples[domain])
        domain_samples[domain] = []  # free memory
        import gc; gc.collect()

    ds = load_dataset("HuggingFaceM4/Docmatix", "images", split="train", streaming=True)
    scanned = 0
    all_done = False

    for item in tqdm(ds, desc="  Docmatix multi-domain scan"):
        scanned += 1

        # Check if all domains are satisfied
        all_kw_done = all(
            (domain_counts[d] + len(domain_samples[d])) >= domain_targets[d]
            for d in domain_keywords if d != "docmatix_general"
        )
        random_count = domain_counts.get("docmatix_general", 0) + len(domain_samples.get("docmatix_general", []))
        random_done = (random_target == 0 or random_count >= random_target)
        if all_kw_done and random_done:
            all_done = True
            break

        images = item.get("images", [])
        if not images:
            continue

        # Parse text
        texts = item.get("texts", [])
        if texts and isinstance(texts[0], dict):
            text_concat = " ".join(
                t.get("user", "") + " " + t.get("assistant", "") for t in texts
            ).lower()
        elif texts:
            text_concat = " ".join(str(t) for t in texts).lower()
        else:
            text_concat = ""

        # Try to match each keyword domain
        matched_any = False
        for domain, kws in domain_keywords.items():
            if domain == "docmatix_general":
                continue
            cur_count = domain_counts[domain] + len(domain_samples[domain])
            if cur_count >= domain_targets[domain]:
                continue
            if not any(kw in text_concat for kw in kws):
                continue

            img = images[0]
            if img.mode != "RGB":
                img = img.convert("RGB")

            vc = visual_complexity_score(img)
            if vc < domain_vc_thresholds[domain]:
                continue

            ph = compute_phash(img)
            if ph in domain_hashes[domain]:
                continue
            domain_hashes[domain].add(ph)

            domain_samples[domain].append({
                "image": img,
                "domain": domain,
                "source": "HuggingFaceM4/Docmatix",
                "source_id": f"docmatix_{domain}_{cur_count}",
                "lang": domain_langs[domain],
                "phash": ph,
                "visual_complexity": vc,
            })
            matched_any = True

            # Flush if buffer full
            if len(domain_samples[domain]) >= flush_every:
                _flush_domain(domain)

            break

        # Random sampling
        if not matched_any and random_target > 0 and random_count < random_target:
            img = images[0]
            if img.mode != "RGB":
                img = img.convert("RGB")
            vc = visual_complexity_score(img)
            if vc >= random_vc_thresh:
                ph = compute_phash(img)
                if "docmatix_general" not in domain_hashes:
                    domain_hashes["docmatix_general"] = set()
                    domain_samples["docmatix_general"] = []
                    domain_counts["docmatix_general"] = 0
                    domain_shard_idx["docmatix_general"] = 0
                if ph not in domain_hashes["docmatix_general"]:
                    domain_hashes["docmatix_general"].add(ph)
                    domain_samples["docmatix_general"].append({
                        "image": img,
                        "domain": "docmatix_general",
                        "source": "HuggingFaceM4/Docmatix",
                        "source_id": f"docmatix_gen_{random_count}",
                        "lang": "en",
                        "phash": ph,
                        "visual_complexity": vc,
                    })
                    if len(domain_samples["docmatix_general"]) >= flush_every:
                        _flush_domain("docmatix_general")

        if scanned % 10000 == 0:
            status = {}
            for d in domain_keywords:
                if d == "docmatix_general":
                    continue
                c = domain_counts[d] + len(domain_samples[d])
                status[d] = f"{c}/{domain_targets[d]}"
            if random_target > 0:
                rc = domain_counts.get("docmatix_general", 0) + len(domain_samples.get("docmatix_general", []))
                status["docmatix_general"] = f"{rc}/{random_target}"
            print(f"    Scanned {scanned}: {status}", flush=True)

    # Flush remaining buffers
    for domain in list(domain_samples.keys()):
        _flush_domain(domain)

    # Build stats
    stats = {}
    all_samples = []
    for domain in list(domain_keywords.keys()) + (["docmatix_general"] if random_target > 0 else []):
        if domain == "docmatix_general" and random_target == 0:
            continue
        stats[domain] = domain_counts.get(domain, 0)

    print(f"\n  Scanned {scanned} items total. Done={all_done}")
    print(f"  Results: {json.dumps(stats, indent=2)}")

    if use_disk:
        # Merge all shards into one dataset
        print(f"  Merging shards from {shard_dir}...")
        from datasets import concatenate_datasets, load_from_disk
        shard_paths = sorted([
            os.path.join(shard_dir, d) for d in os.listdir(shard_dir)
            if os.path.isdir(os.path.join(shard_dir, d))
        ])
        if shard_paths:
            datasets_list = [load_from_disk(p) for p in shard_paths]
            merged = concatenate_datasets(datasets_list)
            print(f"  Merged: {len(merged)} samples")
            return merged, stats
        return None, stats

    # In-memory mode (Phase 1): collect remaining from buffers
    # (buffers already flushed to domain_counts, domain_samples is empty)
    # This path shouldn't be hit if use_disk=True
    return all_samples, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["phase1", "phase2"], default="phase1")
    parser.add_argument("--output_dir", default="data/domain_supplement/")
    parser.add_argument("--domains", nargs="+", default=None,
                        help="Domains to collect. Default: all except docmatix_general")
    parser.add_argument("--include_docmatix_general", action="store_true",
                        help="Include docmatix_general (for ablation C)")
    parser.add_argument("--oracle", action="store_true",
                        help="Collect V3 oracle data (for ablation D)")
    parser.add_argument("--oracle_per_domain", type=int, default=600)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.oracle:
        print("=" * 60)
        print("Collecting V3 oracle data (experiment D)")
        print("=" * 60)
        oracle_samples = collect_v3_oracle(args.phase, args.oracle_per_domain)
        if oracle_samples:
            ds = Dataset.from_list(oracle_samples)
            output_path = os.path.join(args.output_dir, f"oracle_{args.phase}_{len(oracle_samples)}")
            ds.save_to_disk(output_path)
            print(f"\nOracle: Saved {len(oracle_samples)} samples to {output_path}")
        return

    # Determine which domains to collect
    all_records = []
    stats = {}

    if args.domains:
        domains = args.domains
    else:
        domains = [d for d in DOMAIN_SOURCES.keys() if d != "docmatix_general"]
        if args.include_docmatix_general:
            domains.append("docmatix_general")

    # Separate non-Docmatix domains (collect individually) vs Docmatix domains (single pass)
    non_docmatix_domains = []
    docmatix_keyword_configs = {}
    include_docmatix_random = False

    for domain in domains:
        if domain not in DOMAIN_SOURCES:
            print(f"Warning: Unknown domain '{domain}', skipping")
            continue
        config = DOMAIN_SOURCES[domain]
        if config["collector"] in ("docmatix_keyword", "docmatix_random"):
            docmatix_keyword_configs[domain] = config
            if config["collector"] == "docmatix_random":
                include_docmatix_random = True
        else:
            non_docmatix_domains.append(domain)

    # 1. Collect non-Docmatix domains individually (e.g. Sujet-Finance)
    for domain in non_docmatix_domains:
        config = DOMAIN_SOURCES[domain]
        collector_fn = COLLECTORS[config["collector"]]

        print(f"\n{'='*60}")
        print(f"[{domain}] Collecting from {config['hf_path']}...")
        print(f"  Target: {config['sample_n'][args.phase]}")
        print(f"{'='*60}")
        t0 = time.time()

        samples = collector_fn(config, args.phase)

        for s in samples:
            s["domain"] = domain
            s["source"] = config["hf_path"]
            s["lang"] = config["lang"]

        all_records.extend(samples)
        stats[domain] = len(samples)
        elapsed = time.time() - t0
        print(f"  -> Collected {len(samples)} samples in {elapsed:.0f}s")

    # 2. Collect all Docmatix domains in a single streaming pass
    if docmatix_keyword_configs:
        # Phase 2 (large scale): flush to disk shards to avoid OOM
        use_disk = (args.phase == "phase2")
        docmatix_result, docmatix_stats = collect_docmatix_multi_domain(
            docmatix_keyword_configs, args.phase,
            include_random=include_docmatix_random,
            output_dir=args.output_dir if use_disk else None,
            flush_every=500,
        )
        if use_disk and docmatix_result is not None:
            # docmatix_result is a merged Dataset; combine with non-docmatix records
            if all_records:
                non_docmatix_ds = Dataset.from_list(all_records)
                from datasets import concatenate_datasets
                final_ds = concatenate_datasets([non_docmatix_ds, docmatix_result])
            else:
                final_ds = docmatix_result
            total_n = len(final_ds)
            output_path = os.path.join(args.output_dir, f"{args.phase}_{total_n}")
            final_ds.save_to_disk(output_path)
            stats.update(docmatix_stats)
            # Cleanup shard dir
            import shutil
            shard_dir = os.path.join(args.output_dir, "_docmatix_shards")
            if os.path.exists(shard_dir):
                shutil.rmtree(shard_dir)
            print(f"\nDone! Saved {total_n} samples to {output_path}")
            print(f"Domain distribution:")
            stats_all = dict(stats)
            print(json.dumps(stats_all, indent=2))

            stats_path = os.path.join(args.output_dir, f"stats_{args.phase}.json")
            with open(stats_path, "w") as f:
                json.dump(stats_all, f, indent=2)
            return
        elif not use_disk and docmatix_result:
            all_records.extend(docmatix_result)
        stats.update(docmatix_stats)

    if not all_records:
        print("No samples collected!")
        return

    # Save as Arrow Dataset (Phase 1 in-memory path)
    ds = Dataset.from_list(all_records)
    output_path = os.path.join(args.output_dir, f"{args.phase}_{len(all_records)}")
    ds.save_to_disk(output_path)

    stats_path = os.path.join(args.output_dir, f"stats_{args.phase}.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nDone! Saved {len(all_records)} samples to {output_path}")
    print(f"Domain distribution:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
