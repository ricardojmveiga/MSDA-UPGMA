#!/usr/bin/env python3
"""
Build per-image taxonomy pickle for metrics pipeline (v2).

Creates a pickle with key "taxonomic_levels" → {level: array} where each
array has 391,374 elements (one per image, string labels, aligned to
paths.json order).

This replaces the broken correct_full_taxonomy_2546species.pkl which has
2540 species names but genus/family/order are all None.

Output: data/taxonomy_per_image_v2.pkl

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import csv
import json
import pickle
import sys
from pathlib import Path

BASE_DIR = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION")

TAXONOMY_CSV = BASE_DIR / "00_embeddings/metadata/species_order_mapping_dual_taxonomy.csv"
PATHS_JSON = BASE_DIR / "00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
OUTPUT = BASE_DIR / "data/taxonomy_per_image_v2.pkl"

# Column mapping
LEVEL_COLUMNS = {
    "species": "Species",
    "genus": "Genus",
    "family": "Family_Updated",
    "order": "Order_BetancurR2017",
}


def main():
    print("=" * 70)
    print("BUILD PER-IMAGE TAXONOMY PICKLE (v2)")
    print("=" * 70)

    # 1. Load taxonomy CSV
    print(f"\n1. Loading taxonomy: {TAXONOMY_CSV.name}")
    taxonomy = {}
    with open(TAXONOMY_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row["Species"]
            taxonomy[sp] = {
                "species": sp,
                "genus": row["Genus"],
                "family": row["Family_Updated"],
                "order": row["Order_BetancurR2017"],
            }
    print(f"   Loaded {len(taxonomy)} species")

    # 2. Load image paths
    print(f"\n2. Loading image paths: {PATHS_JSON.name}")
    with open(PATHS_JSON, "r") as f:
        paths = json.load(f)
    N = len(paths)
    print(f"   {N} image paths loaded")

    # 3. Build per-image arrays
    print(f"\n3. Building per-image taxonomy arrays...")
    levels = {level: [] for level in LEVEL_COLUMNS}
    missing = set()

    for i, p in enumerate(paths):
        species_name = Path(p).parent.name
        if species_name not in taxonomy:
            missing.add(species_name)
            # Use species name as fallback for all levels
            for level in LEVEL_COLUMNS:
                levels[level].append(f"UNKNOWN_{species_name}")
            continue
        tax = taxonomy[species_name]
        for level in LEVEL_COLUMNS:
            levels[level].append(tax[level])

        if (i + 1) % 100000 == 0:
            print(f"   Processed {i + 1}/{N}...")

    print(f"   Done. {N} images processed.")
    if missing:
        print(f"   WARNING: {len(missing)} species not found in taxonomy")

    # 4. Verify
    print(f"\n4. Verification:")
    for level in LEVEL_COLUMNS:
        n_unique = len(set(levels[level]))
        print(f"   {level:12s}: {n_unique:5d} unique values, {len(levels[level]):,} elements")

    # 5. Save
    print(f"\n5. Saving to: {OUTPUT}")
    result = {"taxonomic_levels": levels}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"   Size: {OUTPUT.stat().st_size / 1024 / 1024:.1f} MB")

    print(f"\n{'=' * 70}")
    print("DONE — Use this file as --taxonomy in generate_metrics.py")
    print(f"{'=' * 70}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
