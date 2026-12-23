#!/usr/bin/env python3
"""
Clustering Quality Metrics: ARI, NMI, HCI
==========================================

Computes clustering quality metrics against ground-truth taxonomy.

Metrics:
- ARI (Adjusted Rand Index): Measures clustering-taxonomy agreement (0-1, higher better)
- NMI (Normalized Mutual Information): Information shared between clustering and taxonomy (0-1, higher better)
- HCI (Hierarchical Clustering Index): Custom metric for hierarchical quality

Usage:
    python3 compute_clustering_metrics.py --hierarchy path/to/hierarchy.pkl
    python3 compute_clustering_metrics.py --all  # Process all hierarchies in results dir

Author: Ricardo J. M. Veiga
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from collections import Counter

# ============================================================================
# CONFIGURATION
# ============================================================================

MANIFEST_FILE = Path("<HPC_SCRATCH>/DINOv3_7B_BFloat16_Extraction/manifest_all_species.csv")
PHYLO_DIR = Path("<CRESCO8_ROOT>/phylogeny_data")
RESULTS_DIR = Path("/PFS/ltmp/<USER>/clustering_metrics")

# ============================================================================
# LOAD TAXONOMY
# ============================================================================

def load_taxonomy() -> pd.DataFrame:
    """
    Load ground-truth taxonomy with species/genus/family/order labels.

    Returns:
        DataFrame with columns: ['image_path', 'species', 'genus', 'family', 'order']
    """
    print(f"Loading taxonomy from {MANIFEST_FILE}...")

    # Load manifest
    manifest = pd.read_csv(MANIFEST_FILE)

    # For now, we only have species labels
    # TODO: Add genus/family/order from phylogenetic tree if available
    taxonomy = manifest[['image_path', 'species']].copy()

    # Extract genus from species name (first word)
    taxonomy['genus'] = taxonomy['species'].str.split().str[0]

    # Placeholder for higher levels (would need actual taxonomy database)
    taxonomy['family'] = 'Unknown'
    taxonomy['order'] = 'Unknown'

    print(f"✓ Loaded {len(taxonomy):,} samples with taxonomy")
    print(f"  Species: {taxonomy['species'].nunique():,}")
    print(f"  Genera:  {taxonomy['genus'].nunique():,}")

    return taxonomy

# ============================================================================
# CLUSTERING METRICS
# ============================================================================

def compute_ari(cluster_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """
    Compute Adjusted Rand Index.

    ARI measures agreement between clustering and ground truth.
    - 1.0: Perfect agreement
    - 0.0: Random clustering
    - Negative: Worse than random

    Args:
        cluster_labels: Cluster assignments (N,)
        true_labels: Ground truth labels (N,)

    Returns:
        ari_score: ARI value
    """
    ari = adjusted_rand_score(true_labels, cluster_labels)
    return ari

def compute_nmi(cluster_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """
    Compute Normalized Mutual Information.

    NMI measures information shared between clustering and taxonomy.
    - 1.0: Perfect mutual information
    - 0.0: No shared information

    Args:
        cluster_labels: Cluster assignments (N,)
        true_labels: Ground truth labels (N,)

    Returns:
        nmi_score: NMI value
    """
    nmi = normalized_mutual_info_score(true_labels, cluster_labels)
    return nmi

def compute_hci(cluster_labels: np.ndarray,
                true_labels: np.ndarray,
                level: int) -> float:
    """
    Compute Hierarchical Clustering Index (custom metric).

    HCI measures how well clusters respect taxonomic boundaries.
    For each cluster, computes purity (fraction of most common taxon).

    Args:
        cluster_labels: Cluster assignments (N,)
        true_labels: Ground truth labels (N,)
        level: Hierarchy level

    Returns:
        hci_score: HCI value (0-1, higher is better)
    """
    unique_clusters = np.unique(cluster_labels)

    purities = []
    for cluster_id in unique_clusters:
        # Get all true labels in this cluster
        cluster_mask = cluster_labels == cluster_id
        cluster_true_labels = true_labels[cluster_mask]

        # Compute purity: fraction of most common label
        if len(cluster_true_labels) == 0:
            continue

        label_counts = Counter(cluster_true_labels)
        most_common_count = label_counts.most_common(1)[0][1]
        purity = most_common_count / len(cluster_true_labels)
        purities.append(purity)

    # HCI is average purity across all clusters
    hci = np.mean(purities) if purities else 0.0
    return hci

# ============================================================================
# PROCESS HIERARCHY
# ============================================================================

def compute_metrics_for_hierarchy(hierarchy_file: Path,
                                  taxonomy: pd.DataFrame,
                                  output_dir: Path) -> Dict:
    """
    Compute ARI/NMI/HCI for all levels of a hierarchy.

    Args:
        hierarchy_file: Path to pickled hierarchy results
        taxonomy: Ground truth taxonomy DataFrame
        output_dir: Where to save metrics

    Returns:
        metrics: Dictionary with metrics for each level
    """
    print(f"\n{'='*80}")
    print(f"Processing: {hierarchy_file.name}")
    print(f"{'='*80}")

    # Load hierarchy
    with open(hierarchy_file, 'rb') as f:
        hierarchy = pickle.load(f)

    print(f"Hierarchy levels: {list(hierarchy.keys())}")

    metrics = {}

    for level, level_data in hierarchy.items():
        print(f"\nLevel {level}:")

        # Get cluster assignments
        if 'cluster_labels' not in level_data:
            print(f"  ⚠️ No cluster labels found for level {level}")
            continue

        cluster_labels = level_data['cluster_labels']
        n_clusters = len(np.unique(cluster_labels))

        print(f"  Clusters: {n_clusters}")
        print(f"  Samples:  {len(cluster_labels):,}")

        # Compute metrics at species level
        species_labels = taxonomy['species'].values[:len(cluster_labels)]
        genus_labels = taxonomy['genus'].values[:len(cluster_labels)]

        ari_species = compute_ari(cluster_labels, species_labels)
        nmi_species = compute_nmi(cluster_labels, species_labels)
        hci_species = compute_hci(cluster_labels, species_labels, level)

        ari_genus = compute_ari(cluster_labels, genus_labels)
        nmi_genus = compute_nmi(cluster_labels, genus_labels)
        hci_genus = compute_hci(cluster_labels, genus_labels, level)

        metrics[f'level_{level}'] = {
            'n_clusters': n_clusters,
            'n_samples': len(cluster_labels),
            'species': {
                'ari': float(ari_species),
                'nmi': float(nmi_species),
                'hci': float(hci_species)
            },
            'genus': {
                'ari': float(ari_genus),
                'nmi': float(nmi_genus),
                'hci': float(hci_genus)
            }
        }

        print(f"  Species - ARI: {ari_species:.4f}, NMI: {nmi_species:.4f}, HCI: {hci_species:.4f}")
        print(f"  Genus   - ARI: {ari_genus:.4f}, NMI: {nmi_genus:.4f}, HCI: {hci_genus:.4f}")

    # Save metrics
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / f"{hierarchy_file.stem}_metrics.json"

    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✓ Metrics saved: {metrics_file}")

    return metrics

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Compute clustering quality metrics (ARI, NMI, HCI)'
    )
    parser.add_argument(
        '--hierarchy',
        type=str,
        help='Path to hierarchy pickle file'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Process all hierarchies in V4++ results directory'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=str(RESULTS_DIR),
        help='Output directory for metrics'
    )

    args = parser.parse_args()

    # Load taxonomy
    taxonomy = load_taxonomy()

    output_dir = Path(args.output)

    if args.all:
        # Find all hierarchy files
        v4_results_dir = Path('/PFS/ltmp/<USER>/C5_multiscale_embedding_analysis/v4_gram_hierarchy')
        hierarchy_files = list(v4_results_dir.rglob('hierarchy*.pkl'))

        print(f"\nFound {len(hierarchy_files)} hierarchy files")

        for hf in hierarchy_files:
            try:
                compute_metrics_for_hierarchy(hf, taxonomy, output_dir)
            except Exception as e:
                print(f"❌ Error processing {hf.name}: {e}")
                continue

    elif args.hierarchy:
        hierarchy_file = Path(args.hierarchy)
        compute_metrics_for_hierarchy(hierarchy_file, taxonomy, output_dir)

    else:
        print("Error: Must specify either --hierarchy or --all")
        return

    print(f"\n✅ Clustering metrics computation complete!")
    print(f"Results saved to: {output_dir}")

if __name__ == '__main__':
    main()
