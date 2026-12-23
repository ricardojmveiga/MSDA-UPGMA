#!/usr/bin/env python3
"""
Compute multi-seed (5-seed) metrics for top self-supervised methods.
Outputs per-level mean±std for NMI, ARI, FMI, V-Measure.

Methods with 5-seed predictions: Agglomerative, FINCH, Leiden, Louvain, SpectralClustering
Seeds: 42, 123, 456, 789, 2024

Author: Ricardo Veiga
"""

import os
import sys
import json
import numpy as np
from collections import defaultdict

# Paths
PRED_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/01_training_methods/predictions_trained"
EMB_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
OUT_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/reports"

# Ground truth
GT_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/data"

METHODS = ["Agglomerative", "FINCH", "Leiden", "Louvain", "SpectralClustering"]
SEEDS = [42, 123, 456, 789, 2024]
LEVELS = ["order", "family", "genus", "species"]
LEVEL_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}

def load_ground_truth():
    """Load ground truth labels for all levels."""
    gt = {}
    gt_dir = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/data/ground_truth"
    for level in LEVELS:
        gt_file = os.path.join(gt_dir, f"ground_truth_{level}.npy")
        if os.path.exists(gt_file):
            gt[level] = np.load(gt_file)
            print(f"  Loaded GT {level}: {len(gt[level])} samples, {len(np.unique(gt[level]))} classes")
        else:
            print(f"  [WARN] Ground truth not found: {gt_file}")
            gt[level] = None
    return gt


def load_predictions(method, level, seed):
    """Load prediction array for a given method/level/seed."""
    if seed == 42:
        # Seed 42 might be the default (no seed suffix)
        fname = f"{method}_{level}_seed42_predictions.npy"
        fpath = os.path.join(PRED_DIR, fname)
        if os.path.exists(fpath):
            return np.load(fpath)
        # Fallback to no-seed file
        fname = f"{method}_{level}_predictions.npy"
        fpath = os.path.join(PRED_DIR, fname)
        if os.path.exists(fpath):
            return np.load(fpath)
    else:
        fname = f"{method}_{level}_seed{seed}_predictions.npy"
        fpath = os.path.join(PRED_DIR, fname)
        if os.path.exists(fpath):
            return np.load(fpath)
    return None


def compute_metrics(gt_labels, pred_labels):
    """Compute clustering metrics."""
    from sklearn.metrics import (
        normalized_mutual_info_score,
        adjusted_rand_score,
        fowlkes_mallows_score,
        v_measure_score,
    )

    # Filter out invalid labels
    valid = (gt_labels >= 0) & (pred_labels >= 0)
    gt = gt_labels[valid]
    pred = pred_labels[valid]

    if len(gt) == 0:
        return {"NMI": 0, "ARI": 0, "FMI": 0, "V_Measure": 0, "K_discovered": 0}

    return {
        "NMI": normalized_mutual_info_score(gt, pred),
        "ARI": adjusted_rand_score(gt, pred),
        "FMI": fowlkes_mallows_score(gt, pred),
        "V_Measure": v_measure_score(gt, pred),
        "K_discovered": len(np.unique(pred)),
    }


def main():
    print("=" * 80)
    print("Multi-Seed Baseline Metrics (Top-5 Self-Supervised)")
    print("=" * 80)

    # Find ground truth
    gt = load_ground_truth()

    # If GT not found via npy, try to derive from taxonomy
    if all(v is None for v in gt.values()):
        print("\n  Attempting to load GT from taxonomy files...")
        tax_file = os.path.join(EMB_DIR, "metadata", "species_order_mapping_dual_taxonomy.csv")
        if os.path.exists(tax_file):
            import csv
            with open(tax_file) as f:
                reader = csv.DictReader(f)
                tax_rows = list(reader)

            # Build path-ordered labels from paths.json
            paths_file = os.path.join(EMB_DIR, "dinov3_7b_ssl_v2.3_512px", "paths.json")
            if os.path.exists(paths_file):
                with open(paths_file) as f:
                    paths = json.load(f)

                # Extract species from paths
                species_from_paths = []
                for p in paths:
                    # Path format: .../images/SpeciesName/image.jpg
                    parts = p.replace("\\", "/").split("/")
                    species_name = parts[-2] if len(parts) >= 2 else "unknown"
                    species_from_paths.append(species_name)

                # Build species→taxonomy lookup
                tax_lookup = {}
                for row in tax_rows:
                    sp = row.get("species", "")
                    tax_lookup[sp] = row

                # Build label arrays
                label_encoders = {}
                for level in LEVELS:
                    col_name = {"order": "order_betancur", "family": "family", "genus": "genus", "species": "species"}
                    col = col_name.get(level, level)
                    encoder = {}
                    labels = []
                    for sp in species_from_paths:
                        if sp in tax_lookup and col in tax_lookup[sp]:
                            val = tax_lookup[sp][col]
                            if val not in encoder:
                                encoder[val] = len(encoder)
                            labels.append(encoder[val])
                        else:
                            labels.append(-1)
                    gt[level] = np.array(labels, dtype=np.int32)
                    label_encoders[level] = encoder
                    n_valid = (gt[level] >= 0).sum()
                    n_classes = len(encoder)
                    print(f"    {level}: {n_classes} classes, {n_valid}/{len(labels)} valid")

    # Compute metrics for each method × level × seed
    all_results = {}

    for method in METHODS:
        print(f"\n--- {method} ---")
        method_results = {}

        for level in LEVELS:
            if gt[level] is None:
                print(f"  {level}: SKIP (no GT)")
                continue

            seed_metrics = []
            for seed in SEEDS:
                pred = load_predictions(method, level, seed)
                if pred is None:
                    print(f"  {level} seed={seed}: prediction not found")
                    continue

                if len(pred) != len(gt[level]):
                    print(f"  {level} seed={seed}: length mismatch pred={len(pred)} gt={len(gt[level])}")
                    continue

                metrics = compute_metrics(gt[level], pred)
                seed_metrics.append(metrics)

            if not seed_metrics:
                print(f"  {level}: NO valid seeds")
                continue

            # Aggregate
            summary = {}
            for metric_name in ["NMI", "ARI", "FMI", "V_Measure", "K_discovered"]:
                values = [m[metric_name] for m in seed_metrics]
                summary[f"{metric_name}_mean"] = np.mean(values)
                summary[f"{metric_name}_std"] = np.std(values)
                summary[f"{metric_name}_values"] = values
            summary["n_seeds"] = len(seed_metrics)

            method_results[level] = summary
            print(f"  {level}: NMI={summary['NMI_mean']:.4f}±{summary['NMI_std']:.4f}, "
                  f"ARI={summary['ARI_mean']:.4f}±{summary['ARI_std']:.4f}, "
                  f"K={summary['K_discovered_mean']:.0f}±{summary['K_discovered_std']:.0f} "
                  f"(n={summary['n_seeds']} seeds)")

        all_results[method] = method_results

    # --- Print formatted table ---
    print("\n" + "=" * 100)
    print("FORMATTED TABLE: Multi-Seed Top-5 Self-Supervised Baselines")
    print("=" * 100)

    header = "{:<25} {:<10} {:>6} {:>16} {:>16} {:>16} {:>16}".format(
        "Method", "Level", "K_true", "NMI", "ARI", "FMI", "V-Measure")
    print(header)
    print("-" * 100)

    for method in METHODS:
        if method not in all_results:
            continue
        for level in LEVELS:
            if level not in all_results[method]:
                continue
            s = all_results[method][level]
            k_true = LEVEL_K[level]
            k_disc = "{:.0f}±{:.0f}".format(s["K_discovered_mean"], s["K_discovered_std"])
            nmi = "{:.4f}±{:.4f}".format(s["NMI_mean"], s["NMI_std"])
            ari = "{:.4f}±{:.4f}".format(s["ARI_mean"], s["ARI_std"])
            fmi = "{:.4f}±{:.4f}".format(s["FMI_mean"], s["FMI_std"])
            vm = "{:.4f}±{:.4f}".format(s["V_Measure_mean"], s["V_Measure_std"])
            line = "{:<25} {:<10} {:>6} {:>16} {:>16} {:>16} {:>16}".format(
                method, level, k_true, nmi, ari, fmi, vm)
            print(line)
        print()

    # --- Save JSON ---
    out_file = os.path.join(OUT_DIR, "MultiSeed-Top5SS-Metrics.json")
    # Convert numpy to native Python for JSON
    def to_native(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_native(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_native(i) for i in obj]
        return obj

    with open(out_file, "w") as f:
        json.dump(to_native(all_results), f, indent=2)
    print(f"\nSaved: {out_file}")

    # --- LaTeX snippet ---
    print("\n" + "=" * 100)
    print("LATEX SNIPPET (for manuscript table)")
    print("=" * 100)
    print()

    for level in LEVELS:
        print(f"% --- {level.upper()} ---")
        for method in METHODS:
            if method not in all_results or level not in all_results[method]:
                continue
            s = all_results[method][level]
            nmi_str = "${:.3f} \\pm {:.3f}$".format(s["NMI_mean"], s["NMI_std"])
            ari_str = "${:.3f} \\pm {:.3f}$".format(s["ARI_mean"], s["ARI_std"])
            vm_str = "${:.3f} \\pm {:.3f}$".format(s["V_Measure_mean"], s["V_Measure_std"])
            print(f"    {method:<25} & {nmi_str} & {ari_str} & {vm_str} \\\\")
        print()


if __name__ == "__main__":
    main()
