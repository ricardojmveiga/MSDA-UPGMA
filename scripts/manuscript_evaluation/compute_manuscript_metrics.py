#!/usr/bin/env python3
"""
Compute Manuscript Metrics - Baseline Evaluation Pipeline
================================================================

Computes fast metrics for per-level baseline comparisons:
- K_discovered, K_true, K_error_pct
- ARI, NMI, Accuracy (with Hungarian alignment)
- Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn
- TaxonomyPurity, NumSingletons
- PhyCoh (Overall, Purity, Fragmentation)
- EVA (from pluggable eva_metric_module.py)

Usage:
    python3 compute_manuscript_metrics.py --method SwAV --level species

Author: Ricardo Veiga
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    confusion_matrix
)

# Import pluggable EVA module
sys.path.insert(0, str(Path(__file__).parent))
from eva_metric_module import compute_eva_score, compute_eva_quick

# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT_DIR = Path("/PFS/ltmp/<USER>/C5_EVALUATION")
EMBEDDINGS_DIR = ROOT_DIR / "00_embeddings" / "dinov3_multiscale_embeddings"
TAXONOMY_FILE = ROOT_DIR / "00_embeddings" / "metadata" / "species_taxonomy_table.csv"
PHYLO_MATRIX_FILE = ROOT_DIR / "00_embeddings" / "metadata" / "complete_distance_matrix_2546.npy"
PREDICTIONS_DIR = ROOT_DIR / "01_training_methods" / "predictions_trained"
RESULTS_DIR = ROOT_DIR / "02_evaluation_manuscript" / "results"
LOGS_DIR = ROOT_DIR / "02_evaluation_manuscript" / "logs"

K_GROUND_TRUTH = {
    'order': 50,
    'family': 255,
    'genus': 981,
    'species': 2546
}

LEVELS = ['order', 'family', 'genus', 'species']


# =============================================================================
# LOGGING
# =============================================================================

def setup_logging(method: str, level: str) -> logging.Logger:
    """Configure logging."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOGS_DIR / f"{method}_{level}_manuscript_{timestamp}.log"

    logger = logging.getLogger(f"{method}_{level}_manuscript")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        logger.handlers.clear()

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


# =============================================================================
# DATA LOADING
# =============================================================================

def load_predictions(method: str, level: str, logger: logging.Logger) -> np.ndarray:
    """Load predictions from training phase."""
    pred_file = PREDICTIONS_DIR / f"{method}_{level}_predictions.npy"
    logger.info(f"Loading predictions from: {pred_file}")

    if not pred_file.exists():
        raise FileNotFoundError(f"Predictions not found: {pred_file}")

    predictions = np.load(pred_file)
    logger.info(f"Loaded {len(predictions)} predictions with {len(np.unique(predictions))} clusters")
    return predictions


def load_embeddings(level: str, logger: logging.Logger) -> np.ndarray:
    """Load embeddings for internal metrics computation."""
    level_path = EMBEDDINGS_DIR / level
    logger.info(f"Loading embeddings from: {level_path}")

    all_features = []
    for rank_file in sorted(level_path.glob('rank*_features.npz')):
        data = np.load(rank_file)
        features = data['features'] if 'features' in data else data['embeddings']
        all_features.append(features)

    if not all_features:
        for rank_file in sorted(level_path.glob('rank*_features.npy')):
            features = np.load(rank_file)
            all_features.append(features)

    if not all_features:
        raise FileNotFoundError(f"No embeddings found in: {level_path}")

    embeddings = np.vstack(all_features).astype(np.float32)
    logger.info(f"Loaded embeddings: {embeddings.shape}")
    return embeddings


def load_taxonomy(level: str, logger: logging.Logger) -> Tuple[np.ndarray, pd.DataFrame]:
    """Load ground truth labels."""
    logger.info(f"Loading taxonomy from: {TAXONOMY_FILE}")

    df = pd.read_csv(TAXONOMY_FILE)
    labels = df[level].values
    unique_labels = np.unique(labels)
    label_to_int = {l: i for i, l in enumerate(unique_labels)}
    int_labels = np.array([label_to_int[l] for l in labels])

    logger.info(f"Loaded {len(int_labels)} labels, {len(unique_labels)} classes")
    return int_labels, df


def load_phylo_matrix(logger: logging.Logger) -> Optional[np.ndarray]:
    """Load phylogenetic distance matrix."""
    if not PHYLO_MATRIX_FILE.exists():
        logger.warning(f"Phylo matrix not found: {PHYLO_MATRIX_FILE}")
        return None

    logger.info(f"Loading phylo matrix from: {PHYLO_MATRIX_FILE}")
    phylo = np.load(PHYLO_MATRIX_FILE)
    logger.info(f"Loaded phylo matrix: {phylo.shape}")
    return phylo


# =============================================================================
# CLUSTERING METRICS
# =============================================================================

def compute_hungarian_accuracy(true_labels: np.ndarray, predictions: np.ndarray) -> float:
    """
    Compute clustering accuracy using Hungarian algorithm for optimal assignment.
    """
    n_classes = max(true_labels.max(), predictions.max()) + 1
    contingency = confusion_matrix(true_labels, predictions, labels=range(n_classes))

    # Hungarian algorithm for optimal assignment
    row_ind, col_ind = linear_sum_assignment(-contingency)

    accuracy = contingency[row_ind, col_ind].sum() / len(true_labels)
    return float(accuracy)


def compute_dunn_index(embeddings: np.ndarray, predictions: np.ndarray,
                       sample_size: int = 5000) -> float:
    """
    Compute Dunn Index: ratio of minimum inter-cluster distance to maximum intra-cluster diameter.

    Optimized with sampling for large datasets.
    """
    from sklearn.metrics.pairwise import euclidean_distances

    unique_clusters = np.unique(predictions)
    n_clusters = len(unique_clusters)

    if n_clusters < 2:
        return 0.0

    np.random.seed(42)

    # Sample for efficiency
    if len(embeddings) > sample_size:
        sample_idx = np.random.choice(len(embeddings), size=sample_size, replace=False)
        embeddings_sample = embeddings[sample_idx]
        predictions_sample = predictions[sample_idx]
    else:
        embeddings_sample = embeddings
        predictions_sample = predictions

    # Compute intra-cluster diameters (max pairwise distance within cluster)
    max_intra = 0.0
    for cluster in unique_clusters:
        mask = predictions_sample == cluster
        if mask.sum() > 1:
            cluster_embs = embeddings_sample[mask]
            # Sample within cluster if too large
            if len(cluster_embs) > 100:
                idx = np.random.choice(len(cluster_embs), size=100, replace=False)
                cluster_embs = cluster_embs[idx]
            dists = euclidean_distances(cluster_embs)
            max_intra = max(max_intra, dists.max())

    if max_intra == 0:
        return 0.0

    # Compute inter-cluster distances (min distance between cluster centroids)
    centroids = []
    for cluster in unique_clusters:
        mask = predictions_sample == cluster
        centroids.append(embeddings_sample[mask].mean(axis=0))
    centroids = np.array(centroids)

    inter_dists = euclidean_distances(centroids)
    np.fill_diagonal(inter_dists, np.inf)
    min_inter = inter_dists.min()

    dunn = min_inter / max_intra
    return float(dunn)


def compute_taxonomy_purity(predictions: np.ndarray, true_labels: np.ndarray) -> float:
    """
    Compute taxonomy purity: fraction of samples in pure clusters.

    A cluster is pure if all its members belong to the same ground truth class.
    """
    unique_clusters = np.unique(predictions)
    n_pure = 0

    for cluster in unique_clusters:
        mask = predictions == cluster
        cluster_labels = true_labels[mask]
        if len(np.unique(cluster_labels)) == 1:
            n_pure += mask.sum()

    return float(n_pure / len(predictions))


def count_singletons(predictions: np.ndarray) -> int:
    """Count number of singleton clusters (clusters with only 1 member)."""
    unique, counts = np.unique(predictions, return_counts=True)
    return int((counts == 1).sum())


# =============================================================================
# PHYLOGENETIC COHERENCE (PhyCoh)
# =============================================================================

def compute_phycoh_metrics(
    predictions: np.ndarray,
    species_labels: np.ndarray,
    phylo_distances: np.ndarray,
    logger: logging.Logger
) -> Dict[str, float]:
    """
    Compute Phylogenetic Coherence (PhyCoh) metrics.

    PhyCoh measures how well clusters respect phylogenetic relationships.
    """
    if phylo_distances is None:
        logger.warning("Phylo distances not available, skipping PhyCoh")
        return {
            'PhyCoh_overall': np.nan,
            'PhyCoh_purity': np.nan,
            'PhyCoh_fragmentation': np.nan,
            'PhyCoh_cluster_ratio': np.nan
        }

    unique_clusters = np.unique(predictions)
    n_clusters = len(unique_clusters)
    n_species = phylo_distances.shape[0]

    # Map species labels to phylo matrix indices
    unique_species = np.unique(species_labels)
    species_to_idx = {sp: i for i, sp in enumerate(unique_species)}

    # Compute within-cluster phylogenetic distances
    within_distances = []
    for cluster in unique_clusters:
        mask = predictions == cluster
        cluster_species = species_labels[mask]
        unique_cluster_species = np.unique(cluster_species)

        if len(unique_cluster_species) > 1:
            indices = [species_to_idx.get(sp, 0) for sp in unique_cluster_species]
            indices = [i for i in indices if i < n_species]

            if len(indices) > 1:
                cluster_phylo = phylo_distances[np.ix_(indices, indices)]
                triu = np.triu_indices(len(indices), k=1)
                within_distances.extend(cluster_phylo[triu].tolist())

    # Compute between-cluster phylogenetic distances (sample)
    between_distances = []
    if n_clusters > 1:
        np.random.seed(42)
        cluster_pairs = []
        for i, c1 in enumerate(unique_clusters):
            for c2 in unique_clusters[i+1:]:
                cluster_pairs.append((c1, c2))

        # Sample pairs
        if len(cluster_pairs) > 100:
            sample_idx = np.random.choice(len(cluster_pairs), size=100, replace=False)
            cluster_pairs = [cluster_pairs[i] for i in sample_idx]

        for c1, c2 in cluster_pairs:
            species_c1 = np.unique(species_labels[predictions == c1])
            species_c2 = np.unique(species_labels[predictions == c2])

            for sp1 in species_c1[:10]:  # Sample species
                for sp2 in species_c2[:10]:
                    idx1 = species_to_idx.get(sp1, 0)
                    idx2 = species_to_idx.get(sp2, 0)
                    if idx1 < n_species and idx2 < n_species:
                        between_distances.append(phylo_distances[idx1, idx2])

    # Compute metrics
    mean_within = np.mean(within_distances) if within_distances else 0.0
    mean_between = np.mean(between_distances) if between_distances else 0.0

    # PhyCoh Overall: ratio of between to within distances (higher = better)
    phycoh_overall = mean_between / mean_within if mean_within > 0 else 0.0

    # PhyCoh Purity: fraction of clusters with low within-cluster phylo distance
    threshold = np.median(phylo_distances[np.triu_indices(n_species, k=1)]) if n_species > 1 else 1.0
    pure_clusters = 0
    for cluster in unique_clusters:
        mask = predictions == cluster
        cluster_species = species_labels[mask]
        unique_cluster_species = np.unique(cluster_species)
        if len(unique_cluster_species) <= 1:
            pure_clusters += 1
        else:
            indices = [species_to_idx.get(sp, 0) for sp in unique_cluster_species]
            indices = [i for i in indices if i < n_species]
            if len(indices) > 1:
                cluster_phylo = phylo_distances[np.ix_(indices, indices)]
                if cluster_phylo.max() < threshold:
                    pure_clusters += 1

    phycoh_purity = pure_clusters / n_clusters if n_clusters > 0 else 0.0

    # PhyCoh Fragmentation: how fragmented species are across clusters
    species_cluster_counts = {}
    for sp in unique_species:
        mask = species_labels == sp
        species_clusters = np.unique(predictions[mask])
        species_cluster_counts[sp] = len(species_clusters)

    fragmentation = np.mean(list(species_cluster_counts.values()))

    # Cluster ratio: discovered K vs expected
    cluster_ratio = n_clusters / len(unique_species) if len(unique_species) > 0 else 0.0

    return {
        'PhyCoh_overall': float(phycoh_overall),
        'PhyCoh_purity': float(phycoh_purity),
        'PhyCoh_fragmentation': float(fragmentation),
        'PhyCoh_cluster_ratio': float(cluster_ratio)
    }


# =============================================================================
# MAIN METRIC COMPUTATION
# =============================================================================

def compute_manuscript_metrics(method: str, level: str) -> Dict[str, Any]:
    """
    Compute all manuscript metrics for a method at a taxonomic level.

    Returns
    -------
    dict
        All computed metrics
    """
    logger = setup_logging(method, level)
    start_time = time.time()

    logger.info("=" * 60)
    logger.info(f"MANUSCRIPT METRICS: {method} @ {level}")
    logger.info("=" * 60)

    try:
        # Load data
        predictions = load_predictions(method, level, logger)
        embeddings = load_embeddings(level, logger)
        true_labels, taxonomy_df = load_taxonomy(level, logger)
        phylo_matrix = load_phylo_matrix(logger)

        # Validate
        if len(predictions) != len(true_labels):
            raise ValueError(f"Shape mismatch: predictions={len(predictions)}, labels={len(true_labels)}")

        if len(predictions) != len(embeddings):
            raise ValueError(f"Shape mismatch: predictions={len(predictions)}, embeddings={len(embeddings)}")

        # Compute K metrics
        K_true = K_GROUND_TRUTH[level]
        K_discovered = len(np.unique(predictions))
        K_error_pct = abs(K_discovered - K_true) / K_true * 100

        logger.info(f"K_true={K_true}, K_discovered={K_discovered}, K_error={K_error_pct:.2f}%")

        # External metrics (require ground truth)
        logger.info("Computing external metrics (ARI, NMI, Accuracy)...")
        ari = adjusted_rand_score(true_labels, predictions)
        nmi = normalized_mutual_info_score(true_labels, predictions)
        accuracy = compute_hungarian_accuracy(true_labels, predictions)

        logger.info(f"  ARI={ari:.4f}, NMI={nmi:.4f}, Accuracy={accuracy:.4f}")

        # Internal metrics (embedding-based)
        logger.info("Computing internal metrics (Silhouette, DB, CH, Dunn)...")
        silhouette = np.nan
        davies_bouldin = np.nan
        calinski = np.nan
        dunn = np.nan

        if K_discovered >= 2:
            # Sample for efficiency
            if len(embeddings) > 50000:
                np.random.seed(42)
                sample_idx = np.random.choice(len(embeddings), size=50000, replace=False)
                emb_sample = embeddings[sample_idx]
                pred_sample = predictions[sample_idx]
            else:
                emb_sample = embeddings
                pred_sample = predictions

            try:
                silhouette = silhouette_score(emb_sample, pred_sample, sample_size=10000)
            except Exception as e:
                logger.warning(f"Silhouette failed: {e}")

            try:
                davies_bouldin = davies_bouldin_score(emb_sample, pred_sample)
            except Exception as e:
                logger.warning(f"Davies-Bouldin failed: {e}")

            try:
                calinski = calinski_harabasz_score(emb_sample, pred_sample)
            except Exception as e:
                logger.warning(f"Calinski-Harabasz failed: {e}")

            try:
                dunn = compute_dunn_index(emb_sample, pred_sample)
            except Exception as e:
                logger.warning(f"Dunn failed: {e}")

        logger.info(f"  Silhouette={silhouette:.4f}, DB={davies_bouldin:.4f}")

        # Taxonomy metrics
        logger.info("Computing taxonomy metrics...")
        taxonomy_purity = compute_taxonomy_purity(predictions, true_labels)
        n_singletons = count_singletons(predictions)

        logger.info(f"  TaxonomyPurity={taxonomy_purity:.4f}, Singletons={n_singletons}")

        # PhyCoh metrics
        logger.info("Computing PhyCoh metrics...")
        species_labels = taxonomy_df['species'].values if 'species' in taxonomy_df.columns else true_labels
        phycoh_metrics = compute_phycoh_metrics(predictions, species_labels, phylo_matrix, logger)

        for k, v in phycoh_metrics.items():
            logger.info(f"  {k}={v:.4f}" if not np.isnan(v) else f"  {k}=NaN")

        # EVA metric (pluggable)
        logger.info("Computing EVA metric...")
        eva_score = np.nan
        eva_pvalue = np.nan

        if phylo_matrix is not None and level == 'species':
            try:
                # Compute species centroids
                unique_species = np.unique(species_labels)
                centroids = []
                for sp in unique_species:
                    mask = species_labels == sp
                    centroids.append(embeddings[mask].mean(axis=0))
                centroids = np.array(centroids)

                # Subset phylo matrix if needed
                n_species = len(unique_species)
                if n_species <= phylo_matrix.shape[0]:
                    phylo_subset = phylo_matrix[:n_species, :n_species]
                    eva_result = compute_eva_score(centroids, phylo_subset)
                    eva_score = eva_result['EVA']
                    eva_pvalue = eva_result['EVA_pvalue']

            except Exception as e:
                logger.warning(f"EVA computation failed: {e}")

        logger.info(f"  EVA={eva_score:.4f}" if not np.isnan(eva_score) else "  EVA=NaN")

        # Compile results
        elapsed_time = time.time() - start_time

        results = {
            'method': method,
            'level': level,
            'status': 'success',
            # K metrics
            'K_true': K_true,
            'K_discovered': K_discovered,
            'K_error_pct': round(K_error_pct, 2),
            # External metrics
            'ARI': round(ari, 4),
            'NMI': round(nmi, 4),
            'Accuracy': round(accuracy, 4),
            # Internal metrics
            'Silhouette': round(silhouette, 4) if not np.isnan(silhouette) else None,
            'DaviesBouldin': round(davies_bouldin, 4) if not np.isnan(davies_bouldin) else None,
            'CalinskiHarabasz': round(calinski, 4) if not np.isnan(calinski) else None,
            'Dunn': round(dunn, 4) if not np.isnan(dunn) else None,
            # Taxonomy metrics
            'TaxonomyPurity': round(taxonomy_purity, 4),
            'NumSingletons': n_singletons,
            # PhyCoh metrics
            'PhyCoh_overall': round(phycoh_metrics['PhyCoh_overall'], 4) if not np.isnan(phycoh_metrics['PhyCoh_overall']) else None,
            'PhyCoh_purity': round(phycoh_metrics['PhyCoh_purity'], 4) if not np.isnan(phycoh_metrics['PhyCoh_purity']) else None,
            'PhyCoh_fragmentation': round(phycoh_metrics['PhyCoh_fragmentation'], 4) if not np.isnan(phycoh_metrics['PhyCoh_fragmentation']) else None,
            'PhyCoh_cluster_ratio': round(phycoh_metrics['PhyCoh_cluster_ratio'], 4) if not np.isnan(phycoh_metrics['PhyCoh_cluster_ratio']) else None,
            # EVA metric
            'EVA': round(eva_score, 4) if not np.isnan(eva_score) else None,
            'EVA_pvalue': round(eva_pvalue, 6) if not np.isnan(eva_pvalue) else None,
            # Metadata
            'n_samples': len(predictions),
            'elapsed_seconds': round(elapsed_time, 2),
            'timestamp': datetime.now().isoformat()
        }

        # Save results
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_file = RESULTS_DIR / f"{method}_{level}_manuscript.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

        logger.info(f"Results saved to: {output_file}")
        logger.info(f"Elapsed time: {elapsed_time:.2f}s")

        return results

    except Exception as e:
        elapsed_time = time.time() - start_time
        logger.error(f"FAILED: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

        return {
            'method': method,
            'level': level,
            'status': 'failed',
            'error': str(e),
            'elapsed_seconds': round(elapsed_time, 2),
            'timestamp': datetime.now().isoformat()
        }


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Compute manuscript metrics")
    parser.add_argument('--method', type=str, required=True, help='Method name')
    parser.add_argument('--level', type=str, choices=LEVELS, required=True, help='Taxonomic level')
    parser.add_argument('--all-levels', action='store_true', help='Compute for all levels')

    args = parser.parse_args()

    if args.all_levels:
        for level in LEVELS:
            result = compute_manuscript_metrics(args.method, level)
            status = result['status']
            print(f"{args.method} @ {level}: {status}")
            if status == 'success':
                print(f"  ARI={result['ARI']}, NMI={result['NMI']}, EVA={result.get('EVA', 'N/A')}")
    else:
        result = compute_manuscript_metrics(args.method, args.level)
        if result['status'] == 'success':
            print(f"\nSUCCESS: {args.method} @ {args.level}")
            print(f"  ARI: {result['ARI']}")
            print(f"  NMI: {result['NMI']}")
            print(f"  Accuracy: {result['Accuracy']}")
            print(f"  K_discovered: {result['K_discovered']} (error: {result['K_error_pct']}%)")
        else:
            print(f"\nFAILED: {args.method} @ {args.level}")
            print(f"  Error: {result.get('error', 'Unknown')}")
            sys.exit(1)


if __name__ == '__main__':
    main()
