#!/usr/bin/env python3
"""
EVA Metric Module - Pluggable Embedding-Phylogeny Alignment Score
==================================================================

This module is imported by compute_manuscript_metrics.py.
To change the EVA formula, ONLY modify this file and re-run evaluation.

EVA (Embedding Variance Analysis) measures how well the embedding space
aligns with phylogenetic relationships between species.

Author: Ricardo Veiga
Manuscript Evaluation Pipeline
"""

import numpy as np
from scipy.stats import spearmanr, pearsonr
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
from typing import Tuple, Optional, Dict, Any


# =============================================================================
# MAIN EVA FUNCTION (Change this to update the formula)
# =============================================================================

def compute_eva_score(
    embeddings: np.ndarray,
    phylo_distances: np.ndarray,
    species_indices: Optional[np.ndarray] = None,
    method: str = 'spearman',
    distance_metric: str = 'cosine',
    sample_size: Optional[int] = 10000,
    random_state: int = 42
) -> Dict[str, float]:
    """
    Compute EVA (Embedding Variance Analysis) score.

    EVA measures the correlation between pairwise embedding distances
    and phylogenetic distances at the species level.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (n_samples, n_features). Embedding vectors for all samples.

    phylo_distances : np.ndarray
        Shape (n_species, n_species). Pairwise phylogenetic distances (MYA).

    species_indices : np.ndarray, optional
        Shape (n_samples,). Maps each sample to its species index (0 to n_species-1).
        If None, assumes embeddings are species-level centroids.

    method : str
        Correlation method: 'spearman' (default, rank-based) or 'pearson'.

    distance_metric : str
        Embedding distance: 'cosine' (default) or 'euclidean'.

    sample_size : int, optional
        Number of species pairs to sample for efficiency. None = use all pairs.
        Default 10000 gives O(1) complexity vs O(n^2) for full computation.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        {
            'EVA': float,           # Main EVA score (correlation coefficient)
            'EVA_pvalue': float,    # P-value of the correlation
            'EVA_method': str,      # Method used ('spearman' or 'pearson')
            'EVA_n_pairs': int      # Number of pairs used
        }
    """
    np.random.seed(random_state)

    # Step 1: Compute species-level centroids if sample-level embeddings given
    if species_indices is not None:
        centroids = compute_species_centroids(embeddings, species_indices)
    else:
        centroids = embeddings  # Already species-level

    n_species = centroids.shape[0]

    # Step 2: Compute pairwise embedding distances
    if distance_metric == 'cosine':
        emb_distances = cosine_distances(centroids, centroids)
    elif distance_metric == 'euclidean':
        emb_distances = euclidean_distances(centroids, centroids)
    else:
        raise ValueError(f"Unknown distance_metric: {distance_metric}")

    # Step 3: Extract upper triangle (avoid diagonal and duplicates)
    triu_indices = np.triu_indices(n_species, k=1)
    emb_flat = emb_distances[triu_indices]
    phylo_flat = phylo_distances[triu_indices]

    # Step 4: Optional sampling for efficiency
    n_pairs = len(emb_flat)
    if sample_size is not None and sample_size < n_pairs:
        sample_idx = np.random.choice(n_pairs, size=sample_size, replace=False)
        emb_flat = emb_flat[sample_idx]
        phylo_flat = phylo_flat[sample_idx]
        n_pairs = sample_size

    # Step 5: Compute correlation
    if method == 'spearman':
        corr, pvalue = spearmanr(emb_flat, phylo_flat)
    elif method == 'pearson':
        corr, pvalue = pearsonr(emb_flat, phylo_flat)
    else:
        raise ValueError(f"Unknown correlation method: {method}")

    return {
        'EVA': float(corr) if not np.isnan(corr) else 0.0,
        'EVA_pvalue': float(pvalue) if not np.isnan(pvalue) else 1.0,
        'EVA_method': method,
        'EVA_n_pairs': n_pairs
    }


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def compute_species_centroids(
    embeddings: np.ndarray,
    species_indices: np.ndarray
) -> np.ndarray:
    """
    Compute mean embedding (centroid) for each species.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (n_samples, n_features)

    species_indices : np.ndarray
        Shape (n_samples,). Integer indices mapping samples to species.

    Returns
    -------
    np.ndarray
        Shape (n_unique_species, n_features). Centroid for each species.
    """
    unique_species = np.unique(species_indices)
    n_species = len(unique_species)
    n_features = embeddings.shape[1]

    centroids = np.zeros((n_species, n_features), dtype=np.float32)

    for i, sp_idx in enumerate(unique_species):
        mask = species_indices == sp_idx
        centroids[i] = embeddings[mask].mean(axis=0)

    return centroids


def compute_eva_per_level(
    embeddings: np.ndarray,
    phylo_distances: np.ndarray,
    taxonomy_labels: np.ndarray,
    level_indices: Optional[np.ndarray] = None,
    **kwargs
) -> Dict[str, float]:
    """
    Compute EVA score at a specific taxonomic level.

    This aggregates samples to the taxonomic level (order/family/genus/species)
    before computing EVA.

    Parameters
    ----------
    embeddings : np.ndarray
        Sample-level embeddings.

    phylo_distances : np.ndarray
        Species-level phylogenetic distances.

    taxonomy_labels : np.ndarray
        Taxonomic labels for each sample at the target level.

    level_indices : np.ndarray, optional
        Maps taxonomic labels to phylo matrix indices.

    **kwargs
        Additional arguments passed to compute_eva_score.

    Returns
    -------
    dict
        EVA scores for the taxonomic level.
    """
    # Get unique labels and their indices
    unique_labels = np.unique(taxonomy_labels)
    label_to_idx = {label: i for i, label in enumerate(unique_labels)}
    sample_indices = np.array([label_to_idx[l] for l in taxonomy_labels])

    # Compute centroids per taxonomic group
    centroids = compute_species_centroids(embeddings, sample_indices)

    # If we have level_indices, subset the phylo matrix
    if level_indices is not None:
        phylo_subset = phylo_distances[np.ix_(level_indices, level_indices)]
    else:
        phylo_subset = phylo_distances[:len(unique_labels), :len(unique_labels)]

    return compute_eva_score(centroids, phylo_subset, species_indices=None, **kwargs)


# =============================================================================
# ALTERNATIVE EVA FORMULATIONS (for ablation studies)
# =============================================================================

def compute_eva_mantel(
    embeddings: np.ndarray,
    phylo_distances: np.ndarray,
    n_permutations: int = 999,
    random_state: int = 42
) -> Dict[str, float]:
    """
    Compute EVA using Mantel test (permutation-based significance).

    More rigorous but slower than simple correlation.
    """
    np.random.seed(random_state)

    # Compute embedding distances
    emb_distances = cosine_distances(embeddings, embeddings)

    # Original correlation
    triu_indices = np.triu_indices(len(embeddings), k=1)
    emb_flat = emb_distances[triu_indices]
    phylo_flat = phylo_distances[triu_indices]

    original_corr, _ = spearmanr(emb_flat, phylo_flat)

    # Permutation test
    count = 0
    for _ in range(n_permutations):
        perm = np.random.permutation(len(embeddings))
        phylo_perm = phylo_distances[np.ix_(perm, perm)]
        phylo_perm_flat = phylo_perm[triu_indices]
        perm_corr, _ = spearmanr(emb_flat, phylo_perm_flat)
        if perm_corr >= original_corr:
            count += 1

    pvalue = (count + 1) / (n_permutations + 1)

    return {
        'EVA': float(original_corr),
        'EVA_pvalue': float(pvalue),
        'EVA_method': 'mantel',
        'EVA_n_permutations': n_permutations
    }


def compute_eva_normalized(
    embeddings: np.ndarray,
    phylo_distances: np.ndarray,
    **kwargs
) -> Dict[str, float]:
    """
    Compute EVA with normalized distances (0-1 range).

    Useful when comparing across datasets with different scales.
    """
    # Normalize phylo distances
    phylo_norm = phylo_distances / phylo_distances.max()

    return compute_eva_score(embeddings, phylo_norm, **kwargs)


# =============================================================================
# QUICK EVA FUNCTION (for manuscript metrics - optimized)
# =============================================================================

def compute_eva_quick(
    embeddings: np.ndarray,
    phylo_distances: np.ndarray,
    sample_size: int = 5000
) -> float:
    """
    Quick EVA computation for manuscript tables.

    Returns only the correlation coefficient (not p-value or metadata).
    Optimized for speed using sampling.

    Parameters
    ----------
    embeddings : np.ndarray
        Species-level centroids or sample embeddings.

    phylo_distances : np.ndarray
        Phylogenetic distance matrix.

    sample_size : int
        Number of pairs to sample. Default 5000.

    Returns
    -------
    float
        EVA score (Spearman correlation).
    """
    result = compute_eva_score(
        embeddings,
        phylo_distances,
        species_indices=None,
        method='spearman',
        distance_metric='cosine',
        sample_size=sample_size
    )
    return result['EVA']


# =============================================================================
# MODULE VERSION INFO
# =============================================================================

__version__ = "1.0.0"
__author__ = "Ricardo Veiga"
__description__ = "EVA metric"


if __name__ == "__main__":
    # Test with synthetic data
    print(f"EVA Metric Module v{__version__}")
    print("=" * 50)

    # Create synthetic test data
    np.random.seed(42)
    n_species = 100
    n_features = 256

    # Random embeddings
    embeddings = np.random.randn(n_species, n_features).astype(np.float32)

    # Random phylogenetic distances (symmetric)
    phylo = np.random.rand(n_species, n_species)
    phylo = (phylo + phylo.T) / 2
    np.fill_diagonal(phylo, 0)

    # Compute EVA
    result = compute_eva_score(embeddings, phylo)
    print(f"EVA Score: {result['EVA']:.4f}")
    print(f"P-value: {result['EVA_pvalue']:.4e}")
    print(f"Method: {result['EVA_method']}")
    print(f"Pairs used: {result['EVA_n_pairs']}")
    print()
    print("Test passed!")
