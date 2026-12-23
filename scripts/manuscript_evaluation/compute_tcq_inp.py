#!/usr/bin/env python3
"""
Compute TCQ and INP Metrics for BioCLIP
==========================================

TCQ (Taxonomic Clustering Quality):
    TCQ = P Ã F Ã R
    - P = Purity (cluster homogeneity)
    - F = Fragmentation penalty
    - R = Retrieval (taxonomic recall)

INP (Inter-Level Nesting Purity):
    INP = Î£ w_l Ã ARI_l
    - Weighted sum of ARI across taxonomic levels
    - Default weights: Order=0.10, Family=0.20, Genus=0.30, Species=0.40

Note: INP was formerly called HCI (Hierarchical Consistency Index).
      TCQ was formerly called CHOIR.

Author: Ricardo Veiga
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import adjusted_rand_score
from collections import Counter
import json
from datetime import datetime


# Configuration
ROOT_DIR = Path("/PFS/ltmp/<USER>/C5_EVALUATION")
TAXONOMY_FILE = ROOT_DIR / "00_embeddings" / "metadata" / "species_taxonomy_table.csv"
PREDICTIONS_DIR = ROOT_DIR / "01_training_methods" / "predictions_trained"
RESULTS_DIR = ROOT_DIR / "02_evaluation_manuscript" / "results"

LEVELS = ['order', 'family', 'genus', 'species']
INP_WEIGHTS = {'order': 0.10, 'family': 0.20, 'genus': 0.30, 'species': 0.40}


def compute_purity(cluster_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """
    Compute Purity (P): Fraction of samples in majority class per cluster.

    P = (1/N) Ã Î£ max_t |c â© t|

    Range: [0, 1], higher is better
    """
    N = len(cluster_labels)
    total_correct = 0

    for cluster in np.unique(cluster_labels):
        mask = cluster_labels == cluster
        cluster_true = true_labels[mask]
        if len(cluster_true) > 0:
            counts = Counter(cluster_true)
            max_count = max(counts.values())
            total_correct += max_count

    return total_correct / N


def compute_fragmentation_penalty(cluster_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """
    Compute Fragmentation Penalty (F): Penalizes over-segmentation.

    F = 1 - (|C| - |T|) / (N - |T|)  when |C| > |T|
    F = 1.0  when |C| <= |T|

    Range: [0, 1], higher is better (less fragmentation)
    """
    N = len(cluster_labels)
    C = len(np.unique(cluster_labels))  # Number of clusters
    T = len(np.unique(true_labels))      # Number of true classes

    if C <= T:
        return 1.0  # No over-fragmentation

    denominator = N - T
    if denominator <= 0:
        return 1.0

    fragmentation = 1.0 - (C - T) / denominator
    return max(0.0, fragmentation)  # Clamp to [0, 1]


def compute_retrieval(cluster_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """
    Compute Retrieval (R): Taxonomic recall - best coverage per true class.

    R = (1/|T|) Ã Î£ max_c |c â© t| / |t|

    Range: [0, 1], higher is better
    """
    unique_true = np.unique(true_labels)
    T = len(unique_true)

    total_recall = 0.0

    for t in unique_true:
        t_mask = true_labels == t
        t_size = t_mask.sum()

        if t_size == 0:
            continue

        # Find best cluster coverage for this true class
        best_coverage = 0
        for c in np.unique(cluster_labels):
            c_mask = cluster_labels == c
            intersection = (t_mask & c_mask).sum()
            if intersection > best_coverage:
                best_coverage = intersection

        total_recall += best_coverage / t_size

    return total_recall / T


def compute_tcq(cluster_labels: np.ndarray, true_labels: np.ndarray) -> dict:
    """
    Compute TCQ (Taxonomic Clustering Quality) metric and its components.

    TCQ = P Ã F Ã R

    Returns dict with:
    - Purity (P)
    - Fragmentation (F)
    - Retrieval (R)
    - TCQ (product)
    """
    P = compute_purity(cluster_labels, true_labels)
    F = compute_fragmentation_penalty(cluster_labels, true_labels)
    R = compute_retrieval(cluster_labels, true_labels)

    TCQ = P * F * R

    return {
        'Purity': round(P, 4),
        'Fragmentation': round(F, 4),
        'Retrieval': round(R, 4),
        'TCQ': round(TCQ, 4)
    }


def compute_inp(predictions_by_level: dict, labels_by_level: dict) -> dict:
    """
    Compute INP (Inter-Level Nesting Purity).

    INP = Î£ w_l Ã ARI_l

    Parameters
    ----------
    predictions_by_level : dict
        {level: predictions_array}
    labels_by_level : dict
        {level: true_labels_array}

    Returns
    -------
    dict with:
    - ARI per level
    - Weight per level
    - Weighted ARI per level
    - INP (total)
    """
    results = {}
    total_inp = 0.0

    for level in LEVELS:
        if level in predictions_by_level and level in labels_by_level:
            pred = predictions_by_level[level]
            true = labels_by_level[level]

            ari = adjusted_rand_score(true, pred)
            weight = INP_WEIGHTS[level]
            weighted_ari = ari * weight

            results[f'{level}_ARI'] = round(ari, 4)
            results[f'{level}_weight'] = weight
            results[f'{level}_weighted_ARI'] = round(weighted_ari, 4)

            total_inp += weighted_ari

    results['INP'] = round(total_inp, 4)
    return results


def main():
    """Compute TCQ and INP for BioCLIP."""
    print("=" * 70)
    print("TCQ and INP Computation for BioCLIP")
    print("=" * 70)
    print(f"Timestamp: {datetime.now()}")

    # Load taxonomy
    print("\nLoading taxonomy...")
    taxonomy = pd.read_csv(TAXONOMY_FILE)
    print(f"Samples: {len(taxonomy)}")

    # Prepare labels
    labels_by_level = {}
    for level in LEVELS:
        labels_by_level[level] = taxonomy[level].astype('category').cat.codes.values

    # Load predictions
    print("\nLoading BioCLIP predictions...")
    predictions_by_level = {}
    for level in LEVELS:
        pred_file = PREDICTIONS_DIR / f"BioCLIP_{level}_predictions.npy"
        if pred_file.exists():
            predictions_by_level[level] = np.load(pred_file)
            print(f"  {level}: {len(np.unique(predictions_by_level[level]))} clusters")
        else:
            print(f"  {level}: NOT FOUND")

    # Compute TCQ at each level
    print("\n" + "=" * 70)
    print("TCQ METRICS (per level)")
    print("=" * 70)

    tcq_results = {}
    for level in LEVELS:
        if level in predictions_by_level:
            tcq = compute_tcq(
                predictions_by_level[level],
                labels_by_level[level]
            )
            tcq_results[level] = tcq
            print(f"\n{level.upper()}:")
            print(f"  Purity (P):         {tcq['Purity']:.4f}")
            print(f"  Fragmentation (F):  {tcq['Fragmentation']:.4f}")
            print(f"  Retrieval (R):      {tcq['Retrieval']:.4f}")
            print(f"  TCQ (PÃFÃR):        {tcq['TCQ']:.4f}")

    # Compute mean TCQ
    if tcq_results:
        mean_tcq = np.mean([r['TCQ'] for r in tcq_results.values()])
        print(f"\nMean TCQ:             {mean_tcq:.4f}")

    # Compute INP
    print("\n" + "=" * 70)
    print("INP METRIC (multi-level)")
    print("=" * 70)

    inp_results = compute_inp(predictions_by_level, labels_by_level)

    print(f"\nLevel       | Weight | ARI      | Weighted ARI")
    print("-" * 50)
    for level in LEVELS:
        ari = inp_results.get(f'{level}_ARI', 0)
        weight = inp_results.get(f'{level}_weight', 0)
        weighted = inp_results.get(f'{level}_weighted_ARI', 0)
        print(f"{level:11s} | {weight:.2f}   | {ari:>7.4f} | {weighted:.4f}")
    print("-" * 50)
    print(f"INP (sum):    {inp_results['INP']:.4f}")

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY: BioCLIP TCQ and INP")
    print("=" * 70)
    print(f"{'Level':10s} | {'TCQ':>7s} | {'P':>6s} | {'F':>6s} | {'R':>6s} | {'ARI':>7s}")
    print("-" * 70)
    for level in LEVELS:
        if level in tcq_results:
            c = tcq_results[level]
            ari = inp_results.get(f'{level}_ARI', 0)
            print(f"{level:10s} | {c['TCQ']:>6.4f} | {c['Purity']:>5.3f} | {c['Fragmentation']:>5.3f} | {c['Retrieval']:>5.3f} | {ari:>6.4f}")
    print("-" * 70)
    if tcq_results:
        print(f"{'MEAN':10s} | {mean_tcq:>6.4f} |")
    print(f"{'INP':10s} | {inp_results['INP']:>6.4f} |")
    print("=" * 70)

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        'method': 'BioCLIP',
        'timestamp': datetime.now().isoformat(),
        'tcq_by_level': tcq_results,
        'mean_tcq': round(mean_tcq, 4) if tcq_results else None,
        'inp': inp_results
    }

    output_file = RESULTS_DIR / "bioclip_tcq_inp.json"
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
