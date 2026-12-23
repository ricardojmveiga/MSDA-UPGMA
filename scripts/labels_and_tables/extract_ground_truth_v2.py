#!/usr/bin/env python3
"""
Extract Ground Truth Labels from Dual Taxonomy (v2)
====================================================

Creates ground truth label arrays for all 5 taxonomic levels from the dual
taxonomy CSV and DINOv3 paths.json. Labels are integer-encoded (sorted
alphabetically for determinism).

Output (391,374 elements each):
  - ground_truth_species.npy    (2540 classes)
  - ground_truth_genus.npy      (982 classes)
  - ground_truth_family.npy     (252 classes)
  - ground_truth_order.npy      (68 classes, Betancur-R 2017)
  - ground_truth_order_ecof.npy (62 classes, ECoF 2026)
  - label_mapping.json          ({level: {string: int}})

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import json
import sys
import numpy as np
from pathlib import Path

# ============================================================================
# PATHS
# ============================================================================

BASE_DIR = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION")

TAXONOMY_CSV = BASE_DIR / "00_embeddings/metadata/species_order_mapping_dual_taxonomy.csv"
PATHS_JSON = BASE_DIR / "00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
OUTPUT_DIR = BASE_DIR / "data/ground_truth"

# Expected class counts (canonical oracle K values)
EXPECTED = {
    "species": 2540,
    "genus": 982,
    "family": 252,
    "order": 68,        # Betancur-R 2017
    "order_ecof": 62,   # ECoF 2026
}

# Column mapping: level -> CSV column name
LEVEL_COLUMNS = {
    "species": "Species",
    "genus": "Genus",
    "family": "Family_Updated",
    "order": "Order_BetancurR2017",
    "order_ecof": "Order_ECoF2026",
}


def main():
    print("=" * 70)
    print("EXTRACT GROUND TRUTH LABELS FROM DUAL TAXONOMY (v2)")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load taxonomy CSV
    # ------------------------------------------------------------------
    print(f"\n1. Loading taxonomy: {TAXONOMY_CSV}")
    import csv
    taxonomy = {}
    with open(TAXONOMY_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row['Species']
            taxonomy[sp] = {
                'species': sp,
                'genus': row['Genus'],
                'family': row['Family_Updated'],
                'order': row['Order_BetancurR2017'],
                'order_ecof': row['Order_ECoF2026'],
            }
    print(f"   Loaded {len(taxonomy)} species")

    # ------------------------------------------------------------------
    # 2. Build label mappings (sorted alphabetically for determinism)
    # ------------------------------------------------------------------
    print("\n2. Building label mappings...")
    mappings = {}
    for level, col in LEVEL_COLUMNS.items():
        unique_labels = sorted(set(v[level] for v in taxonomy.values()))
        mappings[level] = {label: i for i, label in enumerate(unique_labels)}
        n = len(unique_labels)
        exp = EXPECTED[level]
        status = "OK" if n == exp else f"MISMATCH (expected {exp})"
        print(f"   {level:12s}: {n:5d} unique classes  [{status}]")

    # ------------------------------------------------------------------
    # 3. Load image paths (defines ordering of 391,374 images)
    # ------------------------------------------------------------------
    print(f"\n3. Loading image paths: {PATHS_JSON.name}")
    with open(PATHS_JSON, 'r') as f:
        paths = json.load(f)
    N = len(paths)
    print(f"   {N} image paths loaded")

    # ------------------------------------------------------------------
    # 4. Extract ground truth arrays
    # ------------------------------------------------------------------
    print(f"\n4. Extracting ground truth labels for {N} images...")
    gt = {level: np.zeros(N, dtype=np.int32) for level in LEVEL_COLUMNS}
    missing = set()

    for i, p in enumerate(paths):
        species_name = Path(p).parent.name
        if species_name not in taxonomy:
            missing.add(species_name)
            continue
        tax = taxonomy[species_name]
        for level in LEVEL_COLUMNS:
            gt[level][i] = mappings[level][tax[level]]
        if (i + 1) % 100000 == 0:
            print(f"   Processed {i + 1}/{N}...")

    print(f"   Done. {N} images processed.")

    if missing:
        print(f"\n   WARNING: {len(missing)} species in paths NOT in taxonomy:")
        for sp in sorted(missing)[:10]:
            print(f"     - {sp}")
        if len(missing) > 10:
            print(f"     ... and {len(missing) - 10} more")

    # ------------------------------------------------------------------
    # 5. Verify
    # ------------------------------------------------------------------
    print(f"\n5. Verification:")
    all_pass = True
    for level in LEVEL_COLUMNS:
        n_unique = len(np.unique(gt[level]))
        exp = EXPECTED[level]
        ok = n_unique == exp
        if not ok:
            all_pass = False
        print(f"   {level:12s}: {n_unique:5d} unique in array  "
              f"(expected {exp:5d})  {'PASS' if ok else 'FAIL'}")

    if not all_pass:
        print("\n   VERIFICATION FAILED — not saving.")
        return 1

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    print(f"\n6. Saving to: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for level in LEVEL_COLUMNS:
        out = OUTPUT_DIR / f"ground_truth_{level}.npy"
        np.save(out, gt[level])
        print(f"   {out.name}: shape={gt[level].shape}, "
              f"dtype={gt[level].dtype}, "
              f"range=[{gt[level].min()}, {gt[level].max()}]")

    # Save label mapping
    mapping_out = OUTPUT_DIR / "label_mapping.json"
    with open(mapping_out, 'w') as f:
        json.dump(mappings, f, indent=2, sort_keys=True)
    print(f"   {mapping_out.name}: {sum(len(v) for v in mappings.values())} total entries")

    print(f"\n{'=' * 70}")
    print("ALL CHECKS PASSED — Ground truth files created successfully.")
    print(f"{'=' * 70}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
