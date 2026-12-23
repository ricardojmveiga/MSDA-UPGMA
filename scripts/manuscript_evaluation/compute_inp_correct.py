#!/usr/bin/env python3
"""
Correct INP (Inter-Level Nesting Purity) Implementation
========================================================

INP measures whether fine-level clusters are properly NESTED within coarse-level clusters.

Note: INP was formerly called HCI (Hierarchical Consistency Index).

Formula (from the paper):

    Ï_f = max_c |C_f â© C_c| / |C_f|   (nesting purity of fine cluster f)

    INP(C_coarse, C_fine) = (1/K_fine) Ã Î£ Ï_f

Where:
- C_f = fine-level cluster (e.g., genus cluster)
- C_c = coarse-level cluster (e.g., family cluster)
- Ï_f = fraction of fine cluster contained in its dominant coarse cluster

Multi-level INP:
- INP(Order, Family): Do family clusters nest within order clusters?
- INP(Family, Genus): Do genus clusters nest within family clusters?
- INP(Genus, Species): Do species clusters nest within genus clusters?

Perfect INP = 1.0 means every fine cluster is fully contained in exactly one coarse cluster.

Author: Ricardo Veiga
"""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import json
from datetime import datetime


# Configuration
ROOT_DIR = Path("/PFS/ltmp/<USER>/C5_EVALUATION")
TAXONOMY_FILE = ROOT_DIR / "00_embeddings" / "metadata" / "species_taxonomy_table.csv"
PREDICTIONS_DIR = ROOT_DIR / "01_training_methods" / "predictions_trained"
RESULTS_DIR = ROOT_DIR / "02_evaluation_manuscript" / "results"

LEVELS = ['order', 'family', 'genus', 'species']
LEVEL_PAIRS = [
    ('order', 'family'),
    ('family', 'genus'),
    ('genus', 'species')
]


def compute_inter_level_inp(coarse_labels: np.ndarray, fine_labels: np.ndarray) -> dict:
    """
    Compute INP (Inter-Level Nesting Purity) between two levels.

    INP measures whether fine-level clusters are properly nested within coarse-level clusters.

    Formula:
        Ï_f = max_c |C_f â© C_c| / |C_f|   (nesting purity of fine cluster f)
        INP = (1/K_fine) Ã Î£ Ï_f

    Parameters
    ----------
    coarse_labels : np.ndarray
        Cluster labels at coarse level (e.g., family predictions)
    fine_labels : np.ndarray
        Cluster labels at fine level (e.g., genus predictions)

    Returns
    -------
    dict with:
        - INP: overall inter-level consistency (0 to 1)
        - K_fine: number of fine clusters
        - K_coarse: number of coarse clusters
        - n_perfect: number of fine clusters with Ï=1.0
        - n_violated: number of fine clusters with Ï<1.0
        - min_purity: minimum purity across fine clusters
        - purities: list of Ï values for each fine cluster
    """
    unique_fine = np.unique(fine_labels)
    K_fine = len(unique_fine)
    K_coarse = len(np.unique(coarse_labels))

    purities = []
    n_perfect = 0
    n_violated = 0

    for fine_cluster in unique_fine:
        # Get samples in this fine cluster
        fine_mask = fine_labels == fine_cluster
        fine_size = fine_mask.sum()

        if fine_size == 0:
            continue

        # Get coarse labels for samples in this fine cluster
        coarse_of_fine = coarse_labels[fine_mask]

        # Find dominant coarse cluster and compute nesting purity
        counter = Counter(coarse_of_fine)
        max_count = counter.most_common(1)[0][1]

        pi_f = max_count / fine_size  # Nesting purity
        purities.append(pi_f)

        if pi_f == 1.0:
            n_perfect += 1
        else:
            n_violated += 1

    # INP = average nesting purity across all fine clusters
    INP = np.mean(purities) if purities else 0.0

    return {
        'INP': round(INP, 4),
        'K_fine': K_fine,
        'K_coarse': K_coarse,
        'n_perfect': n_perfect,
        'n_violated': n_violated,
        'pct_perfect': round(100 * n_perfect / K_fine, 1) if K_fine > 0 else 0,
        'min_purity': round(min(purities), 4) if purities else 0.0,
        'mean_purity': round(np.mean(purities), 4) if purities else 0.0,
        'std_purity': round(np.std(purities), 4) if purities else 0.0
    }


def compute_multi_level_inp(predictions_by_level: dict) -> dict:
    """
    Compute INP across all adjacent taxonomic level pairs.

    Level pairs:
        - Order â Family
        - Family â Genus
        - Genus â Species

    Parameters
    ----------
    predictions_by_level : dict
        {level_name: cluster_labels_array}

    Returns
    -------
    dict with INP for each level pair and overall summary
    """
    results = {}
    inp_values = []

    for coarse_level, fine_level in LEVEL_PAIRS:
        if coarse_level not in predictions_by_level or fine_level not in predictions_by_level:
            continue

        coarse_pred = predictions_by_level[coarse_level]
        fine_pred = predictions_by_level[fine_level]

        inp_result = compute_inter_level_inp(coarse_pred, fine_pred)
        results[f'{coarse_level}_{fine_level}'] = inp_result
        inp_values.append(inp_result['INP'])

    # Overall INP summary
    if inp_values:
        results['overall'] = {
            'mean_INP': round(np.mean(inp_values), 4),
            'min_INP': round(min(inp_values), 4),
            'max_INP': round(max(inp_values), 4),
            'n_pairs': len(inp_values)
        }

    return results


def main():
    """Compute correct INP for BioCLIP predictions."""
    print("=" * 70)
    print("CORRECT INP (Inter-Level Nesting Purity) for BioCLIP")
    print("=" * 70)
    print(f"Timestamp: {datetime.now()}")
    print()
    print("INP measures whether fine clusters are NESTED within coarse clusters.")
    print("Ï_f = max_c |C_f â© C_c| / |C_f| (nesting purity)")
    print("INP = (1/K_fine) Ã Î£ Ï_f")
    print()

    # Load taxonomy
    print("Loading taxonomy...")
    taxonomy = pd.read_csv(TAXONOMY_FILE)
    print(f"Samples: {len(taxonomy)}")

    # Load predictions
    print("\nLoading BioCLIP predictions...")
    predictions = {}
    for level in LEVELS:
        pred_file = PREDICTIONS_DIR / f"BioCLIP_{level}_predictions.npy"
        if pred_file.exists():
            predictions[level] = np.load(pred_file)
            print(f"  {level}: {len(np.unique(predictions[level]))} clusters")
        else:
            print(f"  {level}: NOT FOUND")

    # Compute INP for each level pair
    print("\n" + "=" * 70)
    print("INTER-LEVEL INP (Nesting Purity)")
    print("=" * 70)

    inp_results = compute_multi_level_inp(predictions)

    print(f"\n{'Level Pair':<20} | {'INP':>7} | {'Perfect':>8} | {'Violated':>8} | {'Min Ï':>7}")
    print("-" * 70)

    for coarse, fine in LEVEL_PAIRS:
        key = f'{coarse}_{fine}'
        if key in inp_results:
            r = inp_results[key]
            print(f"{coarse} â {fine:<11} | {r['INP']:>7.4f} | {r['n_perfect']:>7d} | {r['n_violated']:>8d} | {r['min_purity']:>7.4f}")

    print("-" * 70)

    if 'overall' in inp_results:
        o = inp_results['overall']
        print(f"{'OVERALL':<20} | Mean: {o['mean_INP']:.4f} | Min: {o['min_INP']:.4f} | Max: {o['max_INP']:.4f}")

    # Detailed breakdown
    print("\n" + "=" * 70)
    print("DETAILED BREAKDOWN")
    print("=" * 70)

    for coarse, fine in LEVEL_PAIRS:
        key = f'{coarse}_{fine}'
        if key in inp_results:
            r = inp_results[key]
            print(f"\n{coarse.upper()} â {fine.upper()}:")
            print(f"  K_coarse: {r['K_coarse']}, K_fine: {r['K_fine']}")
            print(f"  INP (mean purity): {r['INP']:.4f} ({r['INP']*100:.1f}%)")
            print(f"  Perfect nesting: {r['n_perfect']}/{r['K_fine']} ({r['pct_perfect']:.1f}%)")
            print(f"  Violated nesting: {r['n_violated']}/{r['K_fine']}")
            print(f"  Min purity: {r['min_purity']:.4f}")
            print(f"  Std purity: {r['std_purity']:.4f}")

    # Interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if 'overall' in inp_results:
        mean_inp = inp_results['overall']['mean_INP']
        min_inp = inp_results['overall']['min_INP']

        print(f"""
BioCLIP INP Analysis:

Mean INP: {mean_inp:.4f} ({mean_inp*100:.1f}%)
Min INP:  {min_inp:.4f} ({min_inp*100:.1f}%)

What this means:
- INP measures whether fine clusters NEST within coarse clusters
- INP = 1.0 means perfect nesting (every genus is in one family, etc.)
- INP < 1.0 means some fine clusters SPAN multiple coarse clusters

""")

        if mean_inp > 0.9:
            print("â EXCELLENT: Near-perfect hierarchical nesting")
        elif mean_inp > 0.7:
            print("â MODERATE: Some nesting violations, may need correction")
        else:
            print("â POOR: Severe nesting violations - hierarchy is not respected")

        print(f"""
Key insight:
- K-Means clusters each level INDEPENDENTLY
- There is NO constraint ensuring genus clusters stay within family clusters
- This explains why INP is low despite BioCLIP having good local structure

This motivates C5-AutoHier which guarantees INP = 1.0 by construction
through top-down constrained partitioning.
""")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        'method': 'BioCLIP',
        'metric': 'INP (Inter-Level Nesting Purity)',
        'definition': 'Inter-level nesting purity: Ï_f = max_c |C_f â© C_c| / |C_f|',
        'timestamp': datetime.now().isoformat(),
        'results': inp_results
    }

    output_file = RESULTS_DIR / "bioclip_inp_correct.json"
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
