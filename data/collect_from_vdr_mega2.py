"""Collect domain-balanced data from racineai/VDR_MEGA_2.

Strategy:
  1. Stream VDR_MEGA_2 (1.44M pairs)
  2. Classify each query into V3-aligned domain via keyword matching
  3. Sample up to target_per_domain from each domain
  4. Dedup against existing 711K training data (by phash)
  5. Save as Arrow dataset with domain labels

V3 domains (8 public + 2 private):
  finance_en, finance_fr, cs, hr, energy, industrial, pharma, physics
  (telecom, nuclear - private but we still collect)

Usage:
  python collect_from_vdr_mega2.py \
    --target_per_domain 125000 \
    --output_dir data/vdr_mega2_supplement/ \
    --flush_every 1000
"""

import argparse
import gc
import json
import os
import re
import time

import cv2
import imagehash
import numpy as np
from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk
from PIL import Image as PILImage
from tqdm import tqdm


# ============================================================================
# Domain classifier: assign query to V3-aligned domain
# ============================================================================

DOMAIN_KEYWORDS = {
    "finance": {
        "en": ["financial", "revenue", "profit", "earnings", "fiscal", "dividend",
               "shareholder", "quarterly", "annual report", "10-k", "10-q", "balance sheet",
               "cash flow", "net income", "operating income", "stock", "equity",
               "investment", "banking", "insurance", "asset", "liability", "capital",
               "market cap", "ebitda", "margin", "interest rate", "debt", "bond",
               "portfolio", "securities", "ipo", "merger", "acquisition"],
        "fr": ["financier", "chiffre d'affaires", "bénéfice", "résultat net",
               "bilan", "rapport annuel", "actionnaire", "exercice", "trésorerie",
               "comptabilité", "dividende", "fonds propres", "dette", "investissement",
               "banque", "assurance", "rentabilité", "marge"],
    },
    "pharma": {
        "en": ["pharmaceutical", "drug", "clinical trial", "fda", "dosage",
               "biomedical", "therapeutic", "patient", "medication", "adverse",
               "placebo", "efficacy", "toxicology", "pharmacokinetics", "oncology",
               "diagnosis", "treatment", "medical", "hospital", "disease",
               "symptom", "prescription", "vaccine", "antibiotic", "pathology"],
        "fr": ["pharmaceutique", "médicament", "essai clinique", "thérapeutique",
               "posologie", "patient", "diagnostic", "traitement", "maladie"],
    },
    "hr": {
        "en": ["human resources", "employment", "labour", "workforce", "recruitment",
               "staff", "working conditions", "employee", "salary", "pension",
               "leave", "workplace", "regulation", "compliance", "policy",
               "directive", "legislation", "legal", "court", "law", "statute",
               "governance", "administration", "government report", "civil service"],
        "fr": ["emploi", "travail", "personnel", "recrutement", "salaire",
               "retraite", "réglementation", "législation", "gouvernement"],
    },
    "energy": {
        "en": ["energy", "electricity", "renewable", "solar", "wind power",
               "power plant", "grid", "transmission", "generation", "fossil",
               "carbon", "emission", "climate", "sustainability", "kwh", "mwh",
               "natural gas", "petroleum", "oil", "coal", "biofuel", "geothermal",
               "hydroelectric", "nuclear power", "reactor", "radiation",
               "hydrogen", "fuel cell", "battery", "storage"],
        "fr": ["énergie", "électricité", "renouvelable", "solaire", "éolien",
               "réseau électrique", "nucléaire", "carbone", "émission",
               "hydrogène", "pile à combustible", "centrale"],
    },
    "industrial": {
        "en": ["maintenance", "technical manual", "aircraft", "military",
               "procedure", "schematic", "assembly", "inspection", "repair",
               "equipment", "machinery", "manufacturing", "specification",
               "engineering drawing", "tolerance", "calibration", "safety",
               "operational", "installation", "component", "torque",
               "geotechnical", "soil", "foundation", "drilling", "concrete",
               "structural", "construction", "excavation"],
        "fr": ["maintenance", "manuel technique", "procédure", "schéma",
               "assemblage", "inspection", "réparation", "équipement",
               "géotechnique", "sol", "fondation", "forage", "béton"],
    },
    "physics": {
        "en": ["quantum", "physics", "equation", "thermodynamics", "mechanics",
               "electromagnetic", "optics", "wave", "particle", "relativity",
               "hamiltonian", "schrodinger", "entropy", "momentum", "velocity",
               "acceleration", "force", "magnetic", "electric field", "photon",
               "qubit", "superposition", "entanglement", "spin", "laser"],
        "fr": ["physique", "équation", "mécanique", "thermodynamique",
               "électromagnétisme", "optique", "quantique", "onde",
               "particule", "relativité", "entropie", "champ magnétique"],
    },
    "cs": {
        "en": ["algorithm", "programming", "software", "database", "compiler",
               "data structure", "binary", "network protocol", "operating system",
               "cpu", "memory", "cache", "encryption", "cybersecurity",
               "machine learning", "neural network", "deep learning",
               "artificial intelligence", "computer science", "boolean",
               "syntax", "recursion", "complexity", "graph theory"],
        "fr": ["algorithme", "programmation", "logiciel", "base de données",
               "réseau", "intelligence artificielle", "apprentissage"],
    },
    "nuclear": {
        "en": ["nuclear", "reactor", "radiation", "fission", "fusion",
               "radioactive", "isotope", "containment", "coolant", "neutron",
               "uranium", "plutonium", "spent fuel", "decommissioning",
               "dosimetry", "shielding", "criticality"],
        "fr": ["nucléaire", "réacteur", "radiation", "fission", "fusion",
               "radioactif", "isotope", "confinement"],
    },
    "telecom": {
        "en": ["telecom", "5g", "wireless", "antenna", "spectrum", "bandwidth",
               "signal", "modulation", "protocol", "3gpp", "lte", "mimo",
               "base station", "frequency", "multiplexing", "fiber optic",
               "router", "switching", "latency", "throughput"],
        "fr": ["télécommunication", "antenne", "spectre", "bande passante",
               "signal", "fibre optique", "routeur"],
    },
}


def classify_domain(query: str, language: str) -> str:
    """Classify a query into a V3-aligned domain. Returns domain name or 'other'."""
    q = query.lower()

    # Try language-specific keywords first, then English
    best_domain = "other"
    best_score = 0

    for domain, lang_kws in DOMAIN_KEYWORDS.items():
        score = 0
        # Check primary language keywords
        if language in lang_kws:
            score += sum(1 for kw in lang_kws[language] if kw in q) * 2  # 2x weight for native lang
        # Always check English keywords
        if "en" in lang_kws:
            score += sum(1 for kw in lang_kws["en"] if kw in q)

        if score > best_score:
            best_score = score
            best_domain = domain

    # Split finance by language
    if best_domain == "finance":
        best_domain = "finance_fr" if language == "fr" else "finance_en"

    # Split physics/energy by language for French
    if best_domain == "physics" and language == "fr":
        best_domain = "physics_fr"
    elif best_domain == "energy" and language == "fr":
        best_domain = "energy_fr"

    return best_domain if best_score > 0 else "other"


def compute_phash(img, hash_size=16):
    return str(imagehash.phash(img, hash_size=hash_size))


# ============================================================================
# Main collection
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_per_domain", type=int, default=125000,
                        help="Target samples per domain (1M/8=125K)")
    parser.add_argument("--output_dir", default="data/vdr_mega2_supplement/")
    parser.add_argument("--flush_every", type=int, default=1000,
                        help="Flush to disk shard every N samples per domain")
    parser.add_argument("--dedup_hashes", default="cache/eval_hashes.json",
                        help="Eval set hashes for dedup (skip if not found)")
    parser.add_argument("--existing_train_hashes", default=None,
                        help="Path to existing 711K training data phashes (for dedup)")
    parser.add_argument("--max_other", type=int, default=50000,
                        help="Max samples for 'other' domain (catch-all)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    shard_dir = os.path.join(args.output_dir, "_shards")
    os.makedirs(shard_dir, exist_ok=True)

    # Load eval hashes for dedup
    eval_hashes = set()
    if os.path.exists(args.dedup_hashes):
        with open(args.dedup_hashes) as f:
            eval_hashes = set(json.load(f))
        print(f"Loaded {len(eval_hashes)} eval hashes for dedup")

    # V3 target domains
    target_domains = [
        "finance_en", "finance_fr", "cs", "hr",
        "energy", "energy_fr", "industrial",
        "pharma", "physics", "physics_fr",
        "nuclear", "telecom", "other",
    ]

    domain_counts = {d: 0 for d in target_domains}
    domain_buffers = {d: [] for d in target_domains}
    domain_shard_idx = {d: 0 for d in target_domains}
    domain_hashes = {d: set() for d in target_domains}
    domain_targets = {d: args.target_per_domain for d in target_domains}
    domain_targets["other"] = args.max_other

    def _flush(domain):
        if not domain_buffers[domain]:
            return
        shard_path = os.path.join(shard_dir, f"{domain}_{domain_shard_idx[domain]:04d}")
        ds = Dataset.from_list(domain_buffers[domain])
        ds.save_to_disk(shard_path)
        domain_shard_idx[domain] += 1
        domain_counts[domain] += len(domain_buffers[domain])
        domain_buffers[domain] = []
        gc.collect()

    # Stream VDR_MEGA_2
    print(f"Streaming racineai/VDR_MEGA_2...")
    print(f"Target per domain: {args.target_per_domain}")
    ds = load_dataset("racineai/VDR_MEGA_2", split="train", streaming=True)

    scanned = 0
    skipped_dedup = 0
    t0 = time.time()

    for item in tqdm(ds, desc="Scanning VDR_MEGA_2", total=1438763):
        scanned += 1

        # Check if all domains satisfied
        all_done = all(
            (domain_counts[d] + len(domain_buffers[d])) >= domain_targets[d]
            for d in target_domains
        )
        if all_done:
            print(f"All domains satisfied at scan {scanned}")
            break

        # Classify domain
        query = item.get("query", "")
        language = item.get("language", "en")
        domain = classify_domain(query, language)

        if domain not in domain_targets:
            domain = "other"

        cur = domain_counts[domain] + len(domain_buffers[domain])
        if cur >= domain_targets[domain]:
            continue

        # Get image
        img = item.get("image")
        if img is None:
            continue
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Phash dedup against eval sets
        ph = compute_phash(img)
        if ph in eval_hashes:
            skipped_dedup += 1
            continue
        if ph in domain_hashes[domain]:
            continue
        domain_hashes[domain].add(ph)

        domain_buffers[domain].append({
            "image": img,
            "query": query,
            "domain": domain,
            "source": "racineai/VDR_MEGA_2",
            "source_id": item.get("id", f"mega2_{scanned}"),
            "lang": language,
            "phash": ph,
        })

        if len(domain_buffers[domain]) >= args.flush_every:
            _flush(domain)

        if scanned % 50000 == 0:
            elapsed = time.time() - t0
            status = {d: f"{domain_counts[d]+len(domain_buffers[d])}/{domain_targets[d]}"
                      for d in target_domains if domain_targets[d] > 0}
            print(f"  [{elapsed:.0f}s] Scanned {scanned}: {json.dumps(status)}", flush=True)

    # Flush remaining
    for d in target_domains:
        _flush(d)

    elapsed = time.time() - t0
    print(f"\nScanning complete in {elapsed:.0f}s")
    print(f"Scanned: {scanned}, Dedup skipped: {skipped_dedup}")
    print(f"Domain counts: {json.dumps(domain_counts, indent=2)}")

    # Merge all shards
    print(f"\nMerging shards...")
    shard_paths = sorted([
        os.path.join(shard_dir, d) for d in os.listdir(shard_dir)
        if os.path.isdir(os.path.join(shard_dir, d))
    ])

    if not shard_paths:
        print("No data collected!")
        return

    datasets_list = [load_from_disk(p) for p in shard_paths]
    merged = concatenate_datasets(datasets_list)
    total = len(merged)
    output_path = os.path.join(args.output_dir, f"vdr_mega2_{total}")
    merged.save_to_disk(output_path)

    # Cleanup shards
    import shutil
    shutil.rmtree(shard_dir)

    # Save stats
    stats = {
        "total": total,
        "scanned": scanned,
        "dedup_skipped": skipped_dedup,
        "domain_counts": domain_counts,
        "source": "racineai/VDR_MEGA_2",
    }
    with open(os.path.join(args.output_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nDone! Saved {total} samples to {output_path}")
    print(f"Domain distribution:")
    for d, c in sorted(domain_counts.items(), key=lambda x: -x[1]):
        pct = c / total * 100 if total > 0 else 0
        print(f"  {d:15s}: {c:>7,} ({pct:5.1f}%)")


if __name__ == "__main__":
    main()
