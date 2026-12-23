#!/usr/bin/env python3
"""
Ground-Truth INP Computation
=============================

Computes Inter-Level Nesting Purity (INP) for ALL combinations of:
  - Ground-truth taxonomy labels (species, genus, family, order)
  - K-means partitions at oracle K values (2540, 982, 252, 68)

Purpose: Establish that INP~0.78 in V10 pipeline is an inherent K-means
limitation, NOT a pipeline failure. Ground-truth INP = 1.0 (taxonomy is
a perfect tree), but K-means INP < 1.0 because K-means doesn't enforce
hierarchical nesting.

Output: JSON report + stdout table showing INP for all 16 pairs:
  GT_species→GT_genus, GT_species→KM_genus, KM_species→GT_genus, KM_species→KM_genus
  (and similarly for genus→family, family→order, etc.)

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import numpy as np
import json
import re
import csv
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import Counter

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score


# ============================================================
# CONSTANTS
# ============================================================

ORACLE_K = {
    "species": 2540,
    "genus": 982,
    "family": 252,
    "order_betancur": 68,
    "order_ecof": 62,
}

DEFAULT_PATHS = {
    "embeddings": Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
                       "/00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"),
    "paths_json": Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
                       "/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"),
    "taxonomy_csv": Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
                         "/00_embeddings/metadata/species_order_mapping_dual_taxonomy.csv"),
    "output_dir": Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
                       "/reports"),
}


# ============================================================
# INP COMPUTATION (same as V10 pipeline)
# ============================================================

def compute_inp(labels_fine: np.ndarray, labels_coarse: np.ndarray) -> float:
    """
    Inter-Level Nesting Purity (INP).

    For each fine cluster j, compute the fraction of its members
    that belong to the dominant coarse cluster. Average over all fine clusters.
    """
    unique_fine = np.unique(labels_fine)
    K_fine = len(unique_fine)

    if K_fine == 0:
        return 0.0

    fine_map = {v: i for i, v in enumerate(unique_fine)}
    unique_coarse = np.unique(labels_coarse)
    coarse_map = {v: i for i, v in enumerate(unique_coarse)}
    K_coarse = len(unique_coarse)

    contingency = np.zeros((K_fine, K_coarse), dtype=np.int64)
    for f, c in zip(labels_fine, labels_coarse):
        contingency[fine_map[f], coarse_map[c]] += 1

    row_sums = contingency.sum(axis=1)
    max_overlaps = contingency.max(axis=1)
    purities = max_overlaps / np.maximum(row_sums, 1)

    return float(np.mean(purities))


def compute_inp_weighted(labels_fine: np.ndarray, labels_coarse: np.ndarray) -> float:
    """
    Weighted INP: weighted by cluster size (larger clusters count more).
    """
    unique_fine = np.unique(labels_fine)
    K_fine = len(unique_fine)

    if K_fine == 0:
        return 0.0

    fine_map = {v: i for i, v in enumerate(unique_fine)}
    unique_coarse = np.unique(labels_coarse)
    coarse_map = {v: i for i, v in enumerate(unique_coarse)}
    K_coarse = len(unique_coarse)

    contingency = np.zeros((K_fine, K_coarse), dtype=np.int64)
    for f, c in zip(labels_fine, labels_coarse):
        contingency[fine_map[f], coarse_map[c]] += 1

    row_sums = contingency.sum(axis=1)
    max_overlaps = contingency.max(axis=1)
    purities = max_overlaps / np.maximum(row_sums, 1)

    # Weight by cluster size
    total = row_sums.sum()
    weights = row_sums / total
    return float(np.sum(purities * weights))


# ============================================================
# TAXONOMY LOADING
# ============================================================

def load_taxonomy(paths_json: Path, taxonomy_csv: Path) -> Dict[str, np.ndarray]:
    """
    Load ground-truth taxonomic labels for all 391,374 images.

    Returns dict with integer label arrays for each level:
      species_labels, genus_labels, family_labels, order_labels
    All aligned with cls_embeddings.npy ordering.
    """
    print("Loading taxonomy...", flush=True)
    t0 = time.time()

    # Load paths (defines image order)
    with open(paths_json) as f:
        paths = json.load(f)
    n_images = len(paths)
    print(f"  {n_images} image paths loaded", flush=True)

    # Extract species name from each path
    species_names = []
    for path in paths:
        match = re.search(r'/images/([^/]+)/', path)
        if match:
            species_names.append(match.group(1))
        else:
            species_names.append("UNKNOWN")

    # Load taxonomy mapping
    taxonomy = {}
    with open(taxonomy_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row['Species']
            taxonomy[sp] = {
                'genus': row['Genus'],
                'family': row['Family_Updated'],
                'order_betancur': row['Order_BetancurR2017'],
                'order_ecof': row['Order_ECoF2026'],
            }
    print(f"  {len(taxonomy)} species in taxonomy mapping", flush=True)

    # Map species names to taxonomy
    species_list = []
    genus_list = []
    family_list = []
    order_betancur_list = []
    order_ecof_list = []
    unmapped = 0

    for sp_name in species_names:
        if sp_name in taxonomy:
            tax = taxonomy[sp_name]
            species_list.append(sp_name)
            genus_list.append(tax['genus'])
            family_list.append(tax['family'])
            order_betancur_list.append(tax['order_betancur'])
            order_ecof_list.append(tax['order_ecof'])
        else:
            unmapped += 1
            species_list.append(sp_name)
            genus_list.append("UNKNOWN")
            family_list.append("UNKNOWN")
            order_betancur_list.append("UNKNOWN")
            order_ecof_list.append("UNKNOWN")

    if unmapped > 0:
        print(f"  WARNING: {unmapped} images with unmapped species", flush=True)

    # Convert to integer labels
    def to_int_labels(string_labels):
        unique = sorted(set(string_labels))
        label_map = {s: i for i, s in enumerate(unique)}
        return np.array([label_map[s] for s in string_labels], dtype=np.int32), unique

    species_labels, species_names_unique = to_int_labels(species_list)
    genus_labels, genus_names_unique = to_int_labels(genus_list)
    family_labels, family_names_unique = to_int_labels(family_list)
    order_b_labels, order_b_names_unique = to_int_labels(order_betancur_list)
    order_e_labels, order_e_names_unique = to_int_labels(order_ecof_list)

    elapsed = time.time() - t0

    print(f"  Species: {len(species_names_unique)} unique", flush=True)
    print(f"  Genera: {len(genus_names_unique)} unique", flush=True)
    print(f"  Families: {len(family_names_unique)} unique", flush=True)
    print(f"  Orders (Betancur-R): {len(order_b_names_unique)} unique", flush=True)
    print(f"  Orders (ECoF): {len(order_e_names_unique)} unique", flush=True)
    print(f"  Taxonomy load time: {elapsed:.1f}s", flush=True)

    return {
        "species": species_labels,
        "genus": genus_labels,
        "family": family_labels,
        "order_betancur": order_b_labels,
        "order_ecof": order_e_labels,
        "n_species": len(species_names_unique),
        "n_genus": len(genus_names_unique),
        "n_family": len(family_names_unique),
        "n_order_betancur": len(order_b_names_unique),
        "n_order_ecof": len(order_e_names_unique),
    }


# ============================================================
# K-MEANS AT ORACLE K
# ============================================================

def run_kmeans(
    embeddings: np.ndarray,
    n_clusters: int,
    seed: int = 42,
    n_init: int = 3,
    batch_size: int = 4096,
    max_iter: int = 200,
) -> Optional[np.ndarray]:
    """MiniBatchKMeans, returns labels or None."""
    n_clusters = max(2, min(n_clusters, len(embeddings) - 1))
    try:
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=seed,
            batch_size=min(batch_size, len(embeddings)),
            max_iter=max_iter,
        )
        return kmeans.fit_predict(embeddings)
    except Exception as e:
        print(f"  WARNING: K-means failed for K={n_clusters}: {e}", flush=True)
        return None


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Ground-Truth INP Computation")
    parser.add_argument("--embeddings", type=str, default=str(DEFAULT_PATHS["embeddings"]))
    parser.add_argument("--paths-json", type=str, default=str(DEFAULT_PATHS["paths_json"]))
    parser.add_argument("--taxonomy-csv", type=str, default=str(DEFAULT_PATHS["taxonomy_csv"]))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_PATHS["output_dir"]))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_total = time.time()

    # Load embeddings
    print(f"Loading embeddings from {args.embeddings}...", flush=True)
    t0 = time.time()
    embeddings = np.load(args.embeddings, mmap_mode="r")
    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"  Shape: {embeddings.shape}, dtype: {embeddings.dtype}", flush=True)
    print(f"  Memory: {embeddings.nbytes / 1e9:.2f} GB", flush=True)
    print(f"  Load time: {time.time() - t0:.1f}s", flush=True)

    # Load taxonomy
    tax = load_taxonomy(Path(args.paths_json), Path(args.taxonomy_csv))

    # Verify alignment
    assert len(tax["species"]) == len(embeddings), \
        f"Mismatch: {len(tax['species'])} labels vs {len(embeddings)} embeddings"

    # K-means at oracle K values
    print(f"\n{'='*60}", flush=True)
    print(f"K-means at Oracle K Values (seed={args.seed})", flush=True)
    print(f"{'='*60}", flush=True)

    km_labels = {}
    for level, K in [("species", ORACLE_K["species"]),
                     ("genus", ORACLE_K["genus"]),
                     ("family", ORACLE_K["family"]),
                     ("order_betancur", ORACLE_K["order_betancur"])]:
        print(f"\n  K-means at K={K} ({level})...", flush=True)
        t0 = time.time()
        labels = run_kmeans(embeddings, K, seed=args.seed)
        elapsed = time.time() - t0
        if labels is not None:
            km_labels[level] = labels
            K_actual = len(np.unique(labels))
            print(f"    K_actual: {K_actual}, time: {elapsed:.1f}s", flush=True)
        else:
            print(f"    FAILED", flush=True)

    # ============================================================
    # Compute ALL INP pairs
    # ============================================================

    print(f"\n{'='*60}", flush=True)
    print(f"INP Computation: All Pairs", flush=True)
    print(f"{'='*60}", flush=True)

    # Define level pairs (fine → coarse)
    level_pairs = [
        ("species", "genus"),
        ("genus", "family"),
        ("family", "order_betancur"),
        # Full chain
        ("species", "family"),
        ("species", "order_betancur"),
        ("genus", "order_betancur"),
    ]

    results = {}

    for fine_level, coarse_level in level_pairs:
        pair_key = f"{fine_level}→{coarse_level}"
        results[pair_key] = {}

        # GT × GT
        gt_fine = tax[fine_level]
        gt_coarse = tax[coarse_level]
        inp_gt_gt = compute_inp(gt_fine, gt_coarse)
        inp_gt_gt_w = compute_inp_weighted(gt_fine, gt_coarse)
        results[pair_key]["GT→GT"] = {"inp": inp_gt_gt, "inp_weighted": inp_gt_gt_w}

        # KM × GT (K-means fine, GT coarse)
        if fine_level in km_labels:
            km_fine = km_labels[fine_level]
            inp_km_gt = compute_inp(km_fine, gt_coarse)
            inp_km_gt_w = compute_inp_weighted(km_fine, gt_coarse)
            results[pair_key]["KM→GT"] = {"inp": inp_km_gt, "inp_weighted": inp_km_gt_w}

        # GT × KM (GT fine, K-means coarse)
        if coarse_level in km_labels:
            km_coarse = km_labels[coarse_level]
            inp_gt_km = compute_inp(gt_fine, km_coarse)
            inp_gt_km_w = compute_inp_weighted(gt_fine, km_coarse)
            results[pair_key]["GT→KM"] = {"inp": inp_gt_km, "inp_weighted": inp_gt_km_w}

        # KM × KM (K-means fine, K-means coarse)
        if fine_level in km_labels and coarse_level in km_labels:
            km_fine = km_labels[fine_level]
            km_coarse = km_labels[coarse_level]
            inp_km_km = compute_inp(km_fine, km_coarse)
            inp_km_km_w = compute_inp_weighted(km_fine, km_coarse)
            results[pair_key]["KM→KM"] = {"inp": inp_km_km, "inp_weighted": inp_km_km_w}

        # Also compute NMI for reference
        nmi_gt = float(normalized_mutual_info_score(gt_fine, gt_coarse, average_method="arithmetic"))
        results[pair_key]["nmi_gt"] = nmi_gt
        if fine_level in km_labels and coarse_level in km_labels:
            nmi_km = float(normalized_mutual_info_score(km_labels[fine_level], km_labels[coarse_level],
                                                         average_method="arithmetic"))
            results[pair_key]["nmi_km"] = nmi_km

    # ============================================================
    # Print results table
    # ============================================================

    print(f"\n{'='*70}", flush=True)
    print(f"RESULTS: Ground-Truth vs K-means INP", flush=True)
    print(f"{'='*70}", flush=True)

    print(f"\n{'Transition':<25s} {'GT→GT':>8s} {'KM→GT':>8s} {'GT→KM':>8s} {'KM→KM':>8s} {'NMI_GT':>8s}", flush=True)
    print(f"{'-'*65}", flush=True)

    for pair_key in results:
        r = results[pair_key]
        gt_gt = f"{r['GT→GT']['inp']:.4f}" if 'GT→GT' in r else "N/A"
        km_gt = f"{r['KM→GT']['inp']:.4f}" if 'KM→GT' in r else "N/A"
        gt_km = f"{r['GT→KM']['inp']:.4f}" if 'GT→KM' in r else "N/A"
        km_km = f"{r['KM→KM']['inp']:.4f}" if 'KM→KM' in r else "N/A"
        nmi = f"{r.get('nmi_gt', 0):.4f}"
        print(f"{pair_key:<25s} {gt_gt:>8s} {km_gt:>8s} {gt_km:>8s} {km_km:>8s} {nmi:>8s}", flush=True)

    print(f"\nKey insight:", flush=True)
    print(f"  GT→GT = 1.0000 (by definition: taxonomy is a perfect tree)", flush=True)
    print(f"  KM→KM < 1.0 (K-means does NOT enforce hierarchical nesting)", flush=True)
    print(f"  The gap GT→GT - KM→KM quantifies K-means nesting limitation", flush=True)

    # Adjacent-level chain for V10 comparison
    print(f"\n{'='*70}", flush=True)
    print(f"V10 Pipeline Comparison (adjacent levels only)", flush=True)
    print(f"{'='*70}", flush=True)

    adjacent = ["species→genus", "genus→family", "family→order_betancur"]
    for pair_key in adjacent:
        r = results[pair_key]
        km_km = r.get("KM→KM", {}).get("inp", "N/A")
        gt_gt = r.get("GT→GT", {}).get("inp", "N/A")
        print(f"  {pair_key:<30s}  GT={gt_gt:.4f}  KM={km_km:.4f}  Gap={gt_gt - km_km:.4f}", flush=True)

    # Mean INP (for V10 comparison)
    km_km_vals = [results[pk].get("KM→KM", {}).get("inp", 0) for pk in adjacent]
    if all(v > 0 for v in km_km_vals):
        mean_km = np.mean(km_km_vals)
        print(f"\n  Mean KM→KM INP (adjacent): {mean_km:.4f}", flush=True)
        print(f"  V10 reported cross-val INP: ~0.782 ± 0.003", flush=True)
        print(f"  Difference: {mean_km - 0.782:+.4f}", flush=True)

    # ============================================================
    # Save results
    # ============================================================

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "method": "ground_truth_inp_computation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "n_images": len(embeddings),
        "taxonomy_counts": {
            "species": tax["n_species"],
            "genus": tax["n_genus"],
            "family": tax["n_family"],
            "order_betancur": tax["n_order_betancur"],
            "order_ecof": tax["n_order_ecof"],
        },
        "kmeans_oracle_K": {k: int(v) for k, v in ORACLE_K.items()},
        "inp_results": {},
        "total_time_s": time.time() - t_total,
    }

    # Serialize results
    for pair_key, r in results.items():
        output["inp_results"][pair_key] = {}
        for combo_key in ["GT→GT", "KM→GT", "GT→KM", "KM→KM"]:
            if combo_key in r:
                output["inp_results"][pair_key][combo_key] = r[combo_key]
        if "nmi_gt" in r:
            output["inp_results"][pair_key]["nmi_gt"] = r["nmi_gt"]
        if "nmi_km" in r:
            output["inp_results"][pair_key]["nmi_km"] = r["nmi_km"]

    output_file = output_dir / "ground_truth_inp_analysis.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_file}", flush=True)

    total_time = time.time() - t_total
    print(f"\nTotal time: {total_time:.1f}s ({total_time/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
