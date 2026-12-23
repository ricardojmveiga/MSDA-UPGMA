#!/usr/bin/env python3
"""
Generate Metrics V2 - Complete V3 Reference Guide Implementation
======================================================================

Computes 22 clustering evaluation metrics for each method × taxonomic level:

NOVEL (3):
  - INP (Ξ): Inter-Level Nesting Purity - cross-level containment
  - TCQ (Φ): Taxonomic Clustering Quality - P × F × R diagnostic composite
  - FCR (ϱ): Fairness-Corrected Ratio - adjusts K-penalty by nesting quality

EXTERNAL (9):
  - BCubed F1, ELM F1, NMI, ARI, FMI, V-Measure, Purity, Homogeneity, Completeness

INTERNAL (4):
  - Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn Index

CLUSTER COUNT (2):
  - CR (Cluster Ratio), K_Error%

LEGACY (4):
  - PhyCoh (Overall/High%/%UB), Accuracy (Hungarian), VPD Correlation, Inter/Intra Ratio

Usage:
  # Single method × level
  python3 generate_metrics_v2.py --method MiniBatchKMeans --level species

  # Batch: all 27 methods × 5 levels → combined CSV
  python3 generate_metrics_v2.py --batch --output-csv results/all_metrics_v2.csv

Author: Ricardo J. M. Veiga
"""

import argparse
import csv
import json
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.metrics.cluster import contingency_matrix

# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION")
PREDICTIONS_DIR = ROOT / "01_training_methods" / "predictions_trained"
EMBEDDINGS_DIR = ROOT / "00_embeddings" / "dinov3_7b_ssl_v2.3_512px"
EMBEDDINGS_FILE = EMBEDDINGS_DIR / "cls_embeddings.npy"
PATHS_JSON = EMBEDDINGS_DIR / "paths.json"
DUAL_TAXONOMY_CSV = ROOT / "00_embeddings" / "metadata" / "species_order_mapping_dual_taxonomy.csv"

# Oracle K values (updated after Perciformes audit)
K_GROUND_TRUTH = {
    'betancur': {'order': 68, 'family': 252, 'genus': 982, 'species': 2540},
    'ecof': {'order': 62, 'family': 252, 'genus': 982, 'species': 2540},
}

# All 27 baseline methods (from methods/__init__.py ALL_METHODS)
ALL_METHODS = [
    'MiniBatchKMeans', 'SpectralClustering', 'Agglomerative', 'DPGMM',
    'L2H', 'BIRCH', 'CompleteLinkage',
    'Louvain', 'Leiden',
    'HDBSCAN',
    'FINCH', 'XMeans',
    'DeepCluster', 'DECS', 'SwAV', 'SCAN', 'ContrastiveClustering',
    'TEMI', 'CPP', 'DeepDPM', 'ICCE',
    'TURTLE', 'DTN',
    'BioCLIP', 'BioCLIP2',
    'PrototypicalNetworks', 'LabelPropagation',
]

LEVELS = ['order', 'family', 'genus', 'species']

# Hierarchy: level → next coarser level (for INP computation)
COARSER_LEVEL = {
    'species': 'genus',
    'genus': 'family',
    'family': 'order',
    'order': None,  # No coarser level
}

logger = logging.getLogger("metrics_v2")


# =============================================================================
# DATA LOADING - Adapted from base_v3.py
# =============================================================================

def load_paths_json() -> List[str]:
    """Load paths.json → list of 391,374 image paths in embedding order."""
    if not PATHS_JSON.exists():
        raise FileNotFoundError(f"paths.json not found: {PATHS_JSON}")
    with open(PATHS_JSON) as f:
        paths = json.load(f)
    return paths


def build_taxonomy_lookup() -> Dict[str, Dict[str, str]]:
    """Build species→{genus, family, order_betancur, order_ecof} from dual-taxonomy CSV."""
    if not DUAL_TAXONOMY_CSV.exists():
        raise FileNotFoundError(f"Dual taxonomy CSV not found: {DUAL_TAXONOMY_CSV}")
    lookup = {}
    with open(DUAL_TAXONOMY_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row['Species']
            lookup[sp] = {
                'genus': row['Genus'],
                'family': row['Family_Updated'],
                'order_betancur': row['Order_BetancurR2017'],
                'order_ecof': row['Order_ECoF2026'],
            }
    return lookup


def load_ground_truth(level: str, taxonomy: str = 'betancur') -> np.ndarray:
    """
    Load ground truth labels for a specific taxonomic level.
    Returns per-IMAGE integer labels (391,374 elements).
    """
    paths = load_paths_json()
    species_names = [p.split('/')[-2] for p in paths]
    N = len(species_names)

    if level == 'species':
        unique_sp = sorted(set(species_names))
        sp_to_int = {sp: i for i, sp in enumerate(unique_sp)}
        return np.array([sp_to_int[sp] for sp in species_names], dtype=np.int64)

    lookup = build_taxonomy_lookup()
    order_key = f'order_{taxonomy}' if level == 'order' else None

    string_labels = []
    for sp_name in species_names:
        if sp_name in lookup:
            if level == 'order':
                string_labels.append(lookup[sp_name][order_key])
            elif level == 'family':
                string_labels.append(lookup[sp_name]['family'])
            elif level == 'genus':
                string_labels.append(lookup[sp_name]['genus'])
        else:
            if level == 'genus':
                string_labels.append(sp_name.split()[0])
            else:
                string_labels.append('UNKNOWN')

    unique_labels = sorted(set(string_labels))
    label_to_int = {label: i for i, label in enumerate(unique_labels)}
    return np.array([label_to_int[l] for l in string_labels], dtype=np.int64)


def load_predictions(method: str, level: str, taxonomy: str = 'betancur') -> Optional[np.ndarray]:
    """Load prediction file for a method × level × taxonomy."""
    if level == 'order' and taxonomy == 'ecof':
        fname = f"{method}_order_ecof_predictions.npy"
    else:
        fname = f"{method}_{level}_predictions.npy"

    pred_path = PREDICTIONS_DIR / fname
    if not pred_path.exists():
        logger.warning(f"Prediction file not found: {pred_path}")
        return None
    return np.load(pred_path)


def load_taxonomy_labels_for_phycoh(level: str, taxonomy: str = 'betancur') -> Dict[str, np.ndarray]:
    """Load taxonomy labels dict needed for PhyCoh and VPD correlation."""
    paths = load_paths_json()
    species_names = [p.split('/')[-2] for p in paths]
    lookup = build_taxonomy_lookup()

    species_arr = np.array(species_names)
    genus_arr = np.array([lookup.get(sp, {}).get('genus', sp.split()[0]) for sp in species_names])
    family_arr = np.array([lookup.get(sp, {}).get('family', 'UNKNOWN') for sp in species_names])

    order_key = f'order_{taxonomy}'
    order_arr = np.array([lookup.get(sp, {}).get(order_key, 'UNKNOWN') for sp in species_names])

    return {
        'species': species_arr,
        'genus': genus_arr,
        'family': family_arr,
        'order': order_arr,
    }


# =============================================================================
# NOVEL METRICS
# =============================================================================

def compute_inp(fine_labels: np.ndarray, coarse_labels: np.ndarray) -> float:
    """
    Compute Inter-Level Nesting Purity (INP / Ξ).

    Measures whether fine-level clusters are fully contained within coarse-level
    clusters, ensuring biologically valid hierarchical structure.

    Args:
        fine_labels: Fine-level cluster assignments (e.g., species predictions)
        coarse_labels: Coarse-level cluster assignments (e.g., genus predictions)

    Returns:
        INP score in [0, 1]. 1.0 = perfect nesting.
    """
    fine_clusters = np.unique(fine_labels)
    K_f = len(fine_clusters)
    if K_f == 0:
        return 0.0

    total_purity = 0.0
    for j in fine_clusters:
        mask = fine_labels == j
        coarse_in_fine = coarse_labels[mask]
        counts = Counter(coarse_in_fine.tolist())
        max_count = max(counts.values())
        p_j = max_count / len(coarse_in_fine)
        total_purity += p_j

    return total_purity / K_f


def compute_tcq(pred_labels: np.ndarray, true_labels: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Compute Taxonomic Clustering Quality (TCQ / Φ) = P × F × R.

    Interpretive composite that diagnoses specific clustering failure modes.

    Returns:
        (TCQ, Purity, Fragmentation, Retrieval)
    """
    n = len(pred_labels)
    pred_clusters = np.unique(pred_labels)
    true_classes = np.unique(true_labels)
    K_pred = len(pred_clusters)
    K_true = len(true_classes)

    # P (Purity): fraction of dominant class in each cluster
    purity_sum = 0
    for k in pred_clusters:
        mask = pred_labels == k
        class_counts = Counter(true_labels[mask].tolist())
        purity_sum += max(class_counts.values())
    P = purity_sum / n if n > 0 else 0.0

    # F (Fragmentation penalty): penalizes over-segmentation
    excess_clusters = max(0, K_pred - K_true)
    F = max(0.0, 1 - (excess_clusters / K_true)) if K_true > 0 else 1.0

    # R (Retrieval / Inverse Purity): fraction of each class captured
    retrieval_sum = 0.0
    for c in true_classes:
        mask = true_labels == c
        class_size = mask.sum()
        cluster_counts = Counter(pred_labels[mask].tolist())
        max_in_cluster = max(cluster_counts.values())
        retrieval_sum += max_in_cluster / class_size
    R = retrieval_sum / len(true_classes) if len(true_classes) > 0 else 0.0

    TCQ = P * F * R
    return TCQ, P, F, R


def compute_fcr(K_pred: int, K_true: int, inp_score: float) -> float:
    """
    Compute Fairness-Corrected Ratio (FCR / ϱ).

    Adjusts K-penalty based on hierarchical nesting quality.
    FCR = CR + Ξ × (1 - CR)

    Returns:
        FCR score in [CR, 1.0]
    """
    if K_pred == 0 or K_true == 0:
        return 0.0
    CR = min(K_pred, K_true) / max(K_pred, K_true)
    return CR + inp_score * (1 - CR)


# =============================================================================
# BCUBED F1 - Efficient via contingency matrix
# =============================================================================

def compute_bcubed_f1(pred_labels: np.ndarray, true_labels: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute BCubed Precision, Recall, and F1.

    BCubed evaluates clustering quality at the item level:
    - Precision: for each item, fraction of cluster-mates from same class
    - Recall: for each item, fraction of class-mates in same cluster

    Efficient O(n) implementation using contingency matrix.

    Reference: Amigó et al. (2009), DOI: 10.1007/s10791-008-9066-8

    Returns:
        (F1, Precision, Recall)
    """
    n = len(pred_labels)
    if n == 0:
        return 0.0, 0.0, 0.0

    # contingency_matrix returns C[i,j] = |true_class_i ∩ pred_cluster_j|
    C = contingency_matrix(true_labels, pred_labels, sparse=True)

    # Cluster sizes: n_{.j} = sum over true classes for each pred cluster
    cluster_sizes = np.array(C.sum(axis=0)).flatten()  # shape: (n_pred_clusters,)

    # Class sizes: n_{i.} = sum over pred clusters for each true class
    class_sizes = np.array(C.sum(axis=1)).flatten()  # shape: (n_true_classes,)

    # BCubed Precision = (1/n) Σ_j Σ_i C[i,j]² / n_{.j}
    # For each pred cluster j: sum of squared intersections / cluster_size
    C_sq = C.multiply(C)  # element-wise square
    prec_per_cluster = np.array(C_sq.sum(axis=0)).flatten()  # Σ_i C[i,j]² for each j
    bcubed_prec = np.sum(prec_per_cluster / np.maximum(cluster_sizes, 1)) / n

    # BCubed Recall = (1/n) Σ_i Σ_j C[i,j]² / n_{i.}
    rec_per_class = np.array(C_sq.sum(axis=1)).flatten()  # Σ_j C[i,j]² for each i
    bcubed_rec = np.sum(rec_per_class / np.maximum(class_sizes, 1)) / n

    if bcubed_prec + bcubed_rec == 0:
        return 0.0, 0.0, 0.0
    f1 = 2 * bcubed_prec * bcubed_rec / (bcubed_prec + bcubed_rec)
    return float(f1), float(bcubed_prec), float(bcubed_rec)


# =============================================================================
# ELM F1 - BCubed excluding self-reference
# =============================================================================

def compute_elm_f1(pred_labels: np.ndarray, true_labels: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute ELM (Extended Label Matching) Precision, Recall, and F1.

    Same as BCubed but excludes self-reference:
    - ELM Precision: (n_{ij} - 1) / (n_{.j} - 1) for items in intersection
    - ELM Recall: (n_{ij} - 1) / (n_{i.} - 1) for items in intersection

    Singletons get precision/recall = 1.0 (no false positives/negatives possible).

    Reference: van Heusden et al. (2024), DOI: 10.1038/s41592-024-02167-5

    Returns:
        (F1, Precision, Recall)
    """
    n = len(pred_labels)
    if n == 0:
        return 0.0, 0.0, 0.0

    C = contingency_matrix(true_labels, pred_labels, sparse=True)
    C_dense = C.toarray()  # Convert for element-wise ops with subtraction

    cluster_sizes = C_dense.sum(axis=0)  # n_{.j}
    class_sizes = C_dense.sum(axis=1)    # n_{i.}

    # ELM Precision: Σ over all items of (n_{ij}-1)/(n_{.j}-1)
    # = Σ_i Σ_j n_{ij} * (n_{ij}-1) / (n_{.j}-1) when n_{.j}>1
    # For singletons (n_{.j}=1): each item gets precision=1, contributing n_{ij}*1
    prec_total = 0.0
    for j in range(C_dense.shape[1]):
        cs = cluster_sizes[j]
        if cs <= 1:
            # Singleton cluster: each item gets precision 1.0
            prec_total += cs  # There's exactly cs=1 item, contributing 1.0
        else:
            # Sum of n_{ij} * (n_{ij}-1) / (cs-1) over all classes i
            col = C_dense[:, j]
            prec_total += np.sum(col * (col - 1)) / (cs - 1)
    elm_prec = prec_total / n

    # ELM Recall: Σ over all items of (n_{ij}-1)/(n_{i.}-1)
    rec_total = 0.0
    for i in range(C_dense.shape[0]):
        cs = class_sizes[i]
        if cs <= 1:
            rec_total += cs
        else:
            row = C_dense[i, :]
            rec_total += np.sum(row * (row - 1)) / (cs - 1)
    elm_rec = rec_total / n

    if elm_prec + elm_rec == 0:
        return 0.0, 0.0, 0.0
    f1 = 2 * elm_prec * elm_rec / (elm_prec + elm_rec)
    return float(f1), float(elm_prec), float(elm_rec)


# =============================================================================
# INTERNAL QUALITY METRICS (require embeddings)
# =============================================================================

def sample_data(embeddings: np.ndarray, labels: np.ndarray, max_samples: int = 20000,
                seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Subsample embeddings and labels for expensive metrics."""
    n = len(embeddings)
    if n <= max_samples:
        return embeddings, labels
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_samples, replace=False)
    return embeddings[idx], labels[idx]


def _safe_metric(fn, *args, **kwargs) -> float:
    """Wrap a metric function with exception handling."""
    try:
        return float(fn(*args, **kwargs))
    except Exception as e:
        logger.warning(f"Metric {fn.__name__} failed: {e}")
        return float("nan")


def compute_internal_metrics(embeddings: np.ndarray, pred_labels: np.ndarray,
                             seed: int = 42) -> Dict[str, float]:
    """Compute Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn Index."""
    # Check we have at least 2 clusters
    n_clusters = len(np.unique(pred_labels))
    if n_clusters < 2:
        logger.warning(f"Only {n_clusters} cluster(s), internal metrics N/A")
        return {
            'Silhouette': float('nan'),
            'Davies_Bouldin': float('nan'),
            'Calinski_Harabasz': float('nan'),
            'Dunn_Index': float('nan'),
        }

    # Sample for Silhouette/DB/CH (50K)
    X_50k, y_50k = sample_data(embeddings, pred_labels, max_samples=50000, seed=seed)
    # Ensure at least 2 clusters in sample
    if len(np.unique(y_50k)) < 2:
        X_50k, y_50k = embeddings, pred_labels

    sil = _safe_metric(silhouette_score, X_50k, y_50k)
    db = _safe_metric(davies_bouldin_score, X_50k, y_50k)
    ch = _safe_metric(calinski_harabasz_score, X_50k, y_50k)

    # Dunn Index (10K sample - uses pdist which is O(n²))
    X_10k, y_10k = sample_data(embeddings, pred_labels, max_samples=10000, seed=seed)
    dunn = _compute_dunn_index(X_10k, y_10k)

    return {
        'Silhouette': sil,
        'Davies_Bouldin': db,
        'Calinski_Harabasz': ch,
        'Dunn_Index': dunn,
    }


def _compute_dunn_index(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Dunn Index: min inter-cluster distance / max intra-cluster diameter."""
    unique_clusters = np.unique(labels)
    if len(unique_clusters) < 2:
        return 0.0

    centers = []
    intra_max = 0.0
    for cluster in unique_clusters:
        mask = labels == cluster
        points = embeddings[mask]
        if len(points) == 0:
            continue
        centers.append(points.mean(axis=0))
        if len(points) > 1:
            dists = pdist(points)
            intra_max = max(intra_max, float(np.max(dists)))

    if len(centers) < 2 or intra_max == 0:
        return 0.0

    centers = np.vstack(centers)
    inter_dists = pdist(centers)
    min_inter = float(np.min(inter_dists)) if inter_dists.size else 0.0
    return min_inter / intra_max


# =============================================================================
# LEGACY METRICS (from v1)
# =============================================================================

def compute_purity(pred_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """Cluster purity: fraction of correctly assigned samples via majority class."""
    n = len(pred_labels)
    if n == 0:
        return 0.0
    total = 0
    for cluster in np.unique(pred_labels):
        mask = pred_labels == cluster
        counts = Counter(true_labels[mask].tolist())
        total += max(counts.values())
    return total / n


def compute_accuracy_hungarian(pred_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """Accuracy via Hungarian (optimal assignment) matching. Returns percentage."""
    clusters = np.unique(pred_labels)
    classes = np.unique(true_labels)
    matrix = np.zeros((len(clusters), len(classes)), dtype=int)
    cluster_map = {c: i for i, c in enumerate(clusters)}
    class_map = {c: i for i, c in enumerate(classes)}
    for i in range(len(pred_labels)):
        ci = cluster_map[pred_labels[i]]
        cj = class_map[true_labels[i]]
        matrix[ci, cj] += 1
    row_ind, col_ind = linear_sum_assignment(-matrix)
    accuracy = matrix[row_ind, col_ind].sum() / len(pred_labels)
    return float(accuracy * 100)


def compute_phylogenetic_coherence(predictions: np.ndarray, tax_levels: Dict) -> Dict[str, float]:
    """Phylogenetic coherence: cluster species-purity analysis."""
    species_labels = tax_levels["species"]
    unique_clusters = np.unique(predictions)
    cluster_scores = []

    for cluster in unique_clusters:
        mask = predictions == cluster
        cluster_species = species_labels[mask]
        if len(cluster_species) == 0:
            continue
        unique_species = np.unique(cluster_species)
        if len(unique_species) <= 1:
            cluster_scores.append(1.0)
        else:
            coherence = 1.0 - (len(unique_species) / len(cluster_species))
            cluster_scores.append(max(0.0, coherence))

    overall = float(np.mean(cluster_scores)) if cluster_scores else float("nan")
    high_pct = float(np.mean(np.array(cluster_scores) >= 0.9) * 100) if cluster_scores else 0.0
    ub = 0.8517
    pct_ub = float(overall / ub * 100) if overall and ub else 0.0

    return {
        "PhyCoh_Overall": overall,
        "PhyCoh_High_pct": high_pct,
        "PhyCoh_pct_UB": pct_ub,
    }


def compute_inter_intra_ratio(embeddings: np.ndarray, labels: np.ndarray,
                               seed: int = 42) -> float:
    """Ratio of mean inter-cluster to mean intra-cluster distance."""
    X, y = sample_data(embeddings, labels, max_samples=10000, seed=seed)
    unique_clusters = np.unique(y)
    if len(unique_clusters) < 2:
        return 0.0

    centers = []
    for cluster in unique_clusters:
        points = X[y == cluster]
        if len(points) > 0:
            centers.append(points.mean(axis=0))
    centers = np.vstack(centers)
    inter_dists = pdist(centers)
    mean_inter = float(np.mean(inter_dists)) if inter_dists.size else 0.0

    intra = []
    for cluster in unique_clusters:
        points = X[y == cluster]
        if len(points) > 1:
            intra.extend(pdist(points).tolist())
    mean_intra = float(np.mean(intra)) if intra else 1.0

    if mean_intra == 0:
        return 0.0
    return mean_inter / mean_intra


def compute_vpd_correlation(embeddings: np.ndarray, tax_levels: Dict,
                             sample_size: int = 1500, pair_samples: int = 75000,
                             seed: int = 42) -> float:
    """Visual-Phylogenetic Distance correlation (Pearson)."""
    n = len(embeddings)
    if n == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.choice(n, size=min(sample_size, n), replace=False)
    pairs = rng.integers(0, len(indices), size=(pair_samples, 2))
    visual = []
    phylo = []

    for i_idx, j_idx in pairs:
        if i_idx == j_idx:
            continue
        a = indices[i_idx]
        b = indices[j_idx]
        visual.append(float(np.linalg.norm(embeddings[a] - embeddings[b])))
        phylo.append(float(_taxonomic_distance(a, b, tax_levels)))

    if not visual or not phylo:
        return float("nan")
    corr, _ = pearsonr(visual, phylo)
    return float(corr)


def _taxonomic_distance(idx_a: int, idx_b: int, tax_levels: Dict) -> int:
    """Hierarchical taxonomic distance between two images (0-4 scale)."""
    if tax_levels["species"][idx_a] == tax_levels["species"][idx_b]:
        return 0
    if tax_levels["genus"][idx_a] == tax_levels["genus"][idx_b]:
        return 1
    if tax_levels["family"][idx_a] == tax_levels["family"][idx_b]:
        return 2
    if tax_levels["order"][idx_a] == tax_levels["order"][idx_b]:
        return 3
    return 4


# =============================================================================
# MAIN METRIC COMPUTATION
# =============================================================================

def compute_all_metrics(
    method: str,
    level: str,
    taxonomy: str = 'betancur',
    embeddings: Optional[np.ndarray] = None,
    skip_internal: bool = False,
    skip_vpd: bool = False,
    seed: int = 42,
) -> Optional[Dict[str, object]]:
    """
    Compute all 22 metrics for a single method × level × taxonomy.

    Args:
        method: Method name (must match prediction filename)
        level: Taxonomic level (order/family/genus/species)
        taxonomy: Taxonomy system (betancur/ecof)
        embeddings: Pre-loaded embeddings (optional, avoids re-loading)
        skip_internal: Skip Silhouette/DB/CH/Dunn (no embeddings needed)
        skip_vpd: Skip VPD correlation
        seed: Random seed

    Returns:
        Dict of all metrics, or None if predictions not found
    """
    logger.info(f"=== {method} @ {level} ({taxonomy}) ===")

    # Load predictions
    preds = load_predictions(method, level, taxonomy)
    if preds is None:
        logger.warning(f"  SKIP: no predictions for {method}_{level}")
        return None

    # Load ground truth
    truth = load_ground_truth(level, taxonomy)

    if len(preds) != len(truth):
        logger.error(f"  Shape mismatch: preds={len(preds)}, truth={len(truth)}")
        return None

    # Cluster count metrics
    K_pred = int(np.unique(preds).size)
    K_true = K_GROUND_TRUTH[taxonomy][level]
    K_error_pct = float((K_pred - K_true) / K_true * 100.0) if K_true > 0 else 0.0
    CR = min(K_pred, K_true) / max(K_pred, K_true) if max(K_pred, K_true) > 0 else 0.0

    results = {
        'method': method,
        'level': level,
        'taxonomy': taxonomy,
        'K_true': K_true,
        'K_discovered': K_pred,
        'K_Error_pct': round(K_error_pct, 4),
        'CR': round(CR, 6),
    }

    # ----- External Metrics (9) -----
    logger.info("  Computing external metrics...")
    t0 = time.time()

    results['NMI'] = float(normalized_mutual_info_score(truth, preds))
    results['ARI'] = float(adjusted_rand_score(truth, preds))
    results['FMI'] = float(fowlkes_mallows_score(truth, preds))
    results['V_Measure'] = float(v_measure_score(truth, preds))
    results['Homogeneity'] = float(homogeneity_score(truth, preds))
    results['Completeness'] = float(completeness_score(truth, preds))
    results['Purity'] = compute_purity(preds, truth)
    results['Accuracy_pct'] = compute_accuracy_hungarian(preds, truth)

    # BCubed F1
    bc_f1, bc_prec, bc_rec = compute_bcubed_f1(preds, truth)
    results['BCubed_F1'] = bc_f1
    results['BCubed_Precision'] = bc_prec
    results['BCubed_Recall'] = bc_rec

    # ELM F1
    elm_f1, elm_prec, elm_rec = compute_elm_f1(preds, truth)
    results['ELM_F1'] = elm_f1
    results['ELM_Precision'] = elm_prec
    results['ELM_Recall'] = elm_rec

    logger.info(f"  External metrics: {time.time() - t0:.1f}s")

    # ----- Novel Metrics (3) -----
    logger.info("  Computing novel metrics...")
    t0 = time.time()

    # TCQ (per-level, no cross-level dependency)
    tcq, tcq_p, tcq_f, tcq_r = compute_tcq(preds, truth)
    results['TCQ'] = tcq
    results['TCQ_Purity'] = tcq_p
    results['TCQ_Fragmentation'] = tcq_f
    results['TCQ_Retrieval'] = tcq_r

    # INP (cross-level: needs coarser level predictions)
    coarser = COARSER_LEVEL.get(level)
    if coarser is not None:
        coarse_preds = load_predictions(method, coarser, taxonomy)
        if coarse_preds is not None and len(coarse_preds) == len(preds):
            inp_score = compute_inp(preds, coarse_preds)
            results['INP'] = inp_score
            # FCR depends on INP
            results['FCR'] = compute_fcr(K_pred, K_true, inp_score)
        else:
            logger.warning(f"  INP: cannot load coarser level '{coarser}' predictions")
            results['INP'] = float('nan')
            results['FCR'] = float('nan')
    else:
        # Order level: no coarser level
        results['INP'] = float('nan')
        results['FCR'] = float('nan')

    logger.info(f"  Novel metrics: {time.time() - t0:.1f}s")

    # ----- Internal Quality Metrics (4) -----
    if not skip_internal:
        logger.info("  Computing internal metrics (requires embeddings)...")
        t0 = time.time()
        if embeddings is None:
            logger.info(f"  Loading embeddings from {EMBEDDINGS_FILE}...")
            embeddings = np.load(EMBEDDINGS_FILE)
        internal = compute_internal_metrics(embeddings, preds, seed=seed)
        results.update(internal)
        logger.info(f"  Internal metrics: {time.time() - t0:.1f}s")
    else:
        results['Silhouette'] = float('nan')
        results['Davies_Bouldin'] = float('nan')
        results['Calinski_Harabasz'] = float('nan')
        results['Dunn_Index'] = float('nan')

    # ----- Legacy Metrics -----
    logger.info("  Computing legacy metrics...")
    t0 = time.time()

    # PhyCoh
    tax_labels = load_taxonomy_labels_for_phycoh(level, taxonomy)
    phycoh = compute_phylogenetic_coherence(preds, tax_labels)
    results.update(phycoh)

    # Inter/Intra Ratio
    if embeddings is not None:
        results['Inter_Intra_Ratio'] = compute_inter_intra_ratio(embeddings, preds, seed=seed)
    else:
        results['Inter_Intra_Ratio'] = float('nan')

    # VPD Correlation
    if not skip_vpd and embeddings is not None:
        results['VPD_Correlation'] = compute_vpd_correlation(embeddings, tax_labels,
                                                              seed=seed)
    else:
        results['VPD_Correlation'] = float('nan')

    logger.info(f"  Legacy metrics: {time.time() - t0:.1f}s")

    # Round all float values
    for k, v in results.items():
        if isinstance(v, float) and not np.isnan(v):
            results[k] = round(v, 6)

    return results


# =============================================================================
# BATCH MODE
# =============================================================================

def run_batch(output_dir: Optional[Path], output_csv: Optional[Path],
              skip_internal: bool = False, skip_vpd: bool = False,
              seed: int = 42) -> None:
    """Run metrics for all 27 methods × 5 levels."""
    all_results = []
    embeddings = None

    # Pre-load embeddings once if needed
    if not skip_internal:
        logger.info(f"Loading embeddings from {EMBEDDINGS_FILE}...")
        embeddings = np.load(EMBEDDINGS_FILE)
        logger.info(f"  Shape: {embeddings.shape}, dtype: {embeddings.dtype}")

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    total = len(ALL_METHODS) * len(LEVELS)
    done = 0

    for method in ALL_METHODS:
        for level in LEVELS:
            # Primary taxonomy (betancur for order, only taxonomy for others)
            result = compute_all_metrics(
                method, level, taxonomy='betancur',
                embeddings=embeddings,
                skip_internal=skip_internal,
                skip_vpd=skip_vpd,
                seed=seed,
            )
            done += 1
            if result:
                all_results.append(result)
                if output_dir:
                    out_file = output_dir / f"{method}_{level}_metrics.json"
                    with open(out_file, 'w') as f:
                        json.dump(result, f, indent=2)
            logger.info(f"  Progress: {done}/{total}")

            # For order level, also compute with ecof taxonomy
            if level == 'order':
                result_ecof = compute_all_metrics(
                    method, level, taxonomy='ecof',
                    embeddings=embeddings,
                    skip_internal=skip_internal,
                    skip_vpd=skip_vpd,
                    seed=seed,
                )
                if result_ecof:
                    all_results.append(result_ecof)
                    if output_dir:
                        out_file = output_dir / f"{method}_order_ecof_metrics.json"
                        with open(out_file, 'w') as f:
                            json.dump(result_ecof, f, indent=2)

    # Write combined CSV
    if output_csv and all_results:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(all_results[0].keys())
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in all_results:
                writer.writerow(row)
        logger.info(f"Wrote {len(all_results)} rows to {output_csv}")

    logger.info(f"Batch complete: {len(all_results)} results collected")


# =============================================================================
# SINGLE-METHOD ENTRY FOR SLURM ARRAY JOBS
# =============================================================================

def run_single_method_all_levels(
    method: str,
    output_dir: Path,
    skip_internal: bool = False,
    skip_vpd: bool = False,
    seed: int = 42,
) -> None:
    """Run all 5 levels for a single method. Loads embeddings once."""
    results = []
    embeddings = None

    if not skip_internal:
        logger.info(f"Loading embeddings from {EMBEDDINGS_FILE}...")
        embeddings = np.load(EMBEDDINGS_FILE)
        logger.info(f"  Shape: {embeddings.shape}")

    output_dir.mkdir(parents=True, exist_ok=True)

    for level in LEVELS:
        result = compute_all_metrics(
            method, level, taxonomy='betancur',
            embeddings=embeddings,
            skip_internal=skip_internal,
            skip_vpd=skip_vpd,
            seed=seed,
        )
        if result:
            results.append(result)
            out_file = output_dir / f"{method}_{level}_metrics.json"
            with open(out_file, 'w') as f:
                json.dump(result, f, indent=2)

        # Order level: also compute ecof
        if level == 'order':
            result_ecof = compute_all_metrics(
                method, level, taxonomy='ecof',
                embeddings=embeddings,
                skip_internal=skip_internal,
                skip_vpd=skip_vpd,
                seed=seed,
            )
            if result_ecof:
                results.append(result_ecof)
                out_file = output_dir / f"{method}_order_ecof_metrics.json"
                with open(out_file, 'w') as f:
                    json.dump(result_ecof, f, indent=2)

    logger.info(f"Method {method}: {len(results)} results saved to {output_dir}")
    return results


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Metrics V2 — Complete V3 Reference Guide Implementation"
    )

    # Mode selection
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--method', type=str, help='Single method name')
    mode.add_argument('--batch', action='store_true', help='Run all 27 methods × 5 levels')
    mode.add_argument('--slurm-method-index', type=int,
                      help='SLURM array index → method name (0-26)')

    # Single mode options
    parser.add_argument('--level', type=str, choices=LEVELS,
                        help='Taxonomic level (required for single mode)')
    parser.add_argument('--taxonomy', type=str, default='betancur',
                        choices=['betancur', 'ecof'],
                        help='Taxonomy system (default: betancur)')

    # Output options
    parser.add_argument('--output', type=Path, help='JSON output (single mode)')
    parser.add_argument('--output-dir', type=Path, help='Dir for per-method JSONs')
    parser.add_argument('--output-csv', type=Path, help='Combined CSV (batch mode)')

    # Performance options
    parser.add_argument('--skip-internal', action='store_true',
                        help='Skip Silhouette/DB/CH/Dunn (no embeddings needed)')
    parser.add_argument('--skip-vpd', action='store_true',
                        help='Skip VPD correlation')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.batch:
        # Batch mode: all methods × all levels
        output_dir = args.output_dir or Path("results/metrics_v2")
        output_csv = args.output_csv or (output_dir / "all_metrics_v2.csv")
        run_batch(output_dir, output_csv,
                  skip_internal=args.skip_internal,
                  skip_vpd=args.skip_vpd,
                  seed=args.seed)

    elif args.slurm_method_index is not None:
        # SLURM array mode: one method, all levels
        idx = args.slurm_method_index
        if idx < 0 or idx >= len(ALL_METHODS):
            logger.error(f"Invalid method index {idx}. Valid: 0-{len(ALL_METHODS)-1}")
            sys.exit(1)
        method = ALL_METHODS[idx]
        output_dir = args.output_dir or Path("results/metrics_v2")
        logger.info(f"SLURM mode: method index {idx} → {method}")
        run_single_method_all_levels(
            method, output_dir,
            skip_internal=args.skip_internal,
            skip_vpd=args.skip_vpd,
            seed=args.seed,
        )

    else:
        # Single mode: one method × one level
        if not args.level:
            parser.error("--level is required for single method mode")
        output = args.output or Path(f"results/{args.method}_{args.level}_metrics.json")
        output.parent.mkdir(parents=True, exist_ok=True)

        result = compute_all_metrics(
            args.method, args.level, args.taxonomy,
            skip_internal=args.skip_internal,
            skip_vpd=args.skip_vpd,
            seed=args.seed,
        )
        if result:
            with open(output, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Saved to {output}")

            # Print summary
            print(f"\n{'='*60}")
            print(f"METRICS: {args.method} @ {args.level} ({args.taxonomy})")
            print(f"{'='*60}")
            for k, v in result.items():
                if k in ('method', 'level', 'taxonomy'):
                    continue
                if isinstance(v, float):
                    print(f"  {k:25s}: {v:>12.6f}")
                else:
                    print(f"  {k:25s}: {v}")
        else:
            logger.error("No results computed")
            sys.exit(1)


if __name__ == "__main__":
    main()
