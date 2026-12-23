"""
Ecological clustering metrics following Markoff et al. 2026.
Author: Ricardo J. M. Veiga
"""

import numpy as np
from sklearn.metrics import v_measure_score, homogeneity_score, completeness_score


def compute_v_measure_components(y_true, y_pred):
    """
    Compute V-measure and its components (homogeneity + completeness).

    V-measure is the harmonic mean of homogeneity and completeness:
    - Homogeneity: How pure are clusters? (each cluster contains only one class)
    - Completeness: Are classes intact? (all members of a class in same cluster)

    Reference: Markoff et al. 2026, arXiv:2602.03894

    Args:
        y_true (array): Ground truth species labels
        y_pred (array): Predicted cluster assignments

    Returns:
        dict: {'v_measure': float, 'homogeneity': float, 'completeness': float}
    """
    v_measure = v_measure_score(y_true, y_pred)
    homogeneity = homogeneity_score(y_true, y_pred)
    completeness = completeness_score(y_true, y_pred)

    return {
        'v_measure': v_measure,
        'homogeneity': homogeneity,
        'completeness': completeness
    }


def isolation_index(y_true, y_pred):
    """
    Compute Isolation Index (II): average purity of cluster neighborhoods.

    For each image, computes the fraction of its cluster-mates that belong to
    the same species. Higher values indicate better species separation.

    Interpretation: "On average, X% of an image's cluster-mates are from the
    same species."

    Reference: Markoff et al. 2026 (Supplementary Methods)

    Args:
        y_true (array): Ground truth species labels (length N)
        y_pred (array): Predicted cluster assignments (length N)

    Returns:
        float: Average isolation index across all images [0, 1]
    """
    n = len(y_true)
    isolation_scores = []

    for i in range(n):
        cluster_i = y_pred[i]
        species_i = y_true[i]

        # Find all images in same cluster (excluding self)
        cluster_mask = (y_pred == cluster_i)
        cluster_mask[i] = False  # Exclude self

        if cluster_mask.sum() == 0:
            # Singleton cluster
            isolation_scores.append(1.0)
            continue

        # Count how many cluster-mates have same species
        same_species_count = ((y_true[cluster_mask] == species_i)).sum()
        total_mates = cluster_mask.sum()

        isolation_scores.append(same_species_count / total_mates)

    return np.mean(isolation_scores)


def effective_cluster_count(y_true, y_pred):
    """
    Compute Effective Cluster Count (ECC): average number of clusters per species.

    Quantifies fragmentation: how many clusters does each species occupy on average?
    - ECC ≈ 1.0: Each species concentrated in single cluster (good)
    - ECC >> 1.0: Species heavily fragmented across clusters (oversplitting)

    Reference: Markoff et al. 2026 (Supplementary Methods)

    Args:
        y_true (array): Ground truth species labels
        y_pred (array): Predicted cluster assignments

    Returns:
        dict: {
            'ecc_mean': float,  # Average clusters per species
            'ecc_std': float,   # Standard deviation
            'ecc_max': int,     # Most fragmented species
            'species_fragmented': float  # Fraction of species in >1 cluster
        }
    """
    unique_species = np.unique(y_true)
    ecc_per_species = []

    for species in unique_species:
        species_mask = (y_true == species)
        clusters_occupied = len(np.unique(y_pred[species_mask]))
        ecc_per_species.append(clusters_occupied)

    ecc_array = np.array(ecc_per_species)

    return {
        'ecc_mean': float(ecc_array.mean()),
        'ecc_std': float(ecc_array.std()),
        'ecc_max': int(ecc_array.max()),
        'species_fragmented': float((ecc_array > 1).mean())
    }


def compute_all_ecological_metrics(y_true, y_pred):
    """
    Compute all ecological metrics in one call.

    Args:
        y_true (array): Ground truth species labels
        y_pred (array): Predicted cluster assignments

    Returns:
        dict: All ecological metrics combined
    """
    results = {}

    # V-measure components
    results.update(compute_v_measure_components(y_true, y_pred))

    # Isolation Index
    results['isolation_index'] = isolation_index(y_true, y_pred)

    # Effective Cluster Count
    ecc_metrics = effective_cluster_count(y_true, y_pred)
    results.update(ecc_metrics)

    return results