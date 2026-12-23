#!/usr/bin/env python3
"""
Evaluate k-NN Accuracy for Embedding Quality
============================================

Computes k-NN accuracy at each taxonomic level:
- Standard SSL accuracy (k=20) for literature comparison
- Hierarchical accuracy per taxonomic level (Order, Family, Genus, Species)

Usage:
    python evaluate_knn.py

Author: Ricardo Veiga
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
import json
from datetime import datetime

# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT_DIR = Path("/PFS/ltmp/<USER>/C5_EVALUATION")
EMBEDDINGS_DIR = ROOT_DIR / "00_embeddings"
TAXONOMY_FILE = EMBEDDINGS_DIR / "metadata" / "species_taxonomy_table.csv"
RESULTS_DIR = ROOT_DIR / "02_evaluation_manuscript" / "results"

# Embedding files
DINOV3_FILE = EMBEDDINGS_DIR / "dinov3_7b" / "embeddings_cls.npy"
BIOCLIP_FILE = EMBEDDINGS_DIR / "bioclip" / "bioclip_embeddings.npy"

# Taxonomic levels
LEVELS = ['order', 'family', 'genus', 'species']

# k-NN parameters
K_STANDARD = 20  # Standard k for SSL evaluation


# =============================================================================
# DATA LOADING
# =============================================================================

def load_taxonomy() -> pd.DataFrame:
    """Load taxonomy table."""
    df = pd.read_csv(TAXONOMY_FILE)
    print(f"Taxonomy loaded: {len(df):,} samples, {df['species'].nunique()} species")
    return df


def load_embeddings(name: str, path: Path) -> np.ndarray:
    """Load and validate embeddings."""
    emb = np.load(path)
    print(f"{name}: {emb.shape}, norm mean: {np.linalg.norm(emb, axis=1).mean():.4f}")

    # Normalize if needed
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if np.std(norms) > 0.01:
        print(f"  Normalizing {name}...")
        emb = emb / (norms + 1e-8)

    return emb


def create_train_test_split(df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Create stratified train/test split by species."""
    np.random.seed(seed)

    train_mask = np.ones(len(df), dtype=bool)

    for species in df['species'].unique():
        species_idx = df[df['species'] == species].index.values
        n_test = max(1, int(len(species_idx) * test_ratio))
        test_idx = np.random.choice(species_idx, size=n_test, replace=False)
        train_mask[test_idx] = False

    test_mask = ~train_mask
    print(f"Split: {train_mask.sum():,} train, {test_mask.sum():,} test")

    return train_mask, test_mask


# =============================================================================
# k-NN EVALUATION
# =============================================================================

def evaluate_knn_accuracy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    k: int = 20
) -> float:
    """Compute k-NN accuracy using majority voting."""

    # Fit kNN on training set
    train_emb = embeddings[train_mask]
    train_labels = labels[train_mask]

    knn = NearestNeighbors(n_neighbors=min(k, len(train_emb)), metric='cosine')
    knn.fit(train_emb)

    # Query test set
    test_emb = embeddings[test_mask]
    test_labels = labels[test_mask]

    _, indices = knn.kneighbors(test_emb)

    # Majority voting
    neighbor_labels = train_labels[indices]
    predictions = np.array([np.bincount(row).argmax() for row in neighbor_labels])

    accuracy = (predictions == test_labels).mean()
    return accuracy


def evaluate_hierarchical_knn(
    embeddings: np.ndarray,
    taxonomy: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    k: int = 20
) -> Dict[str, float]:
    """Evaluate k-NN accuracy at each taxonomic level."""

    results = {}

    for level in LEVELS:
        # Encode labels
        le = LabelEncoder()
        labels = le.fit_transform(taxonomy[level].values)
        n_classes = len(le.classes_)

        # Use min(k, n_classes) for this level
        k_level = min(k, n_classes)

        acc = evaluate_knn_accuracy(embeddings, labels, train_mask, test_mask, k=k_level)
        results[level] = acc
        print(f"  {level:10s}: {acc*100:.1f}% (k={k_level}, {n_classes} classes)")

    # Mean hierarchical accuracy
    results['mean'] = np.mean([results[l] for l in LEVELS])

    return results


# =============================================================================
# OUTPUT
# =============================================================================

def print_knn_table(all_results: Dict[str, Dict[str, float]]):
    """Print formatted k-NN comparison table."""

    print("\n" + "=" * 70)
    print("Embedding Quality (k-NN Accuracy %)")
    print("=" * 70)

    header = f"{'Embedding':20s} | {'Order':>8s} | {'Family':>8s} | {'Genus':>8s} | {'Species':>8s} | {'Mean':>8s}"
    print(header)
    print("-" * 70)

    for name, results in all_results.items():
        row = f"{name:20s} | {results['order']*100:>7.1f}% | {results['family']*100:>7.1f}% | {results['genus']*100:>7.1f}% | {results['species']*100:>7.1f}% | {results['mean']*100:>7.1f}%"
        print(row)

    print("=" * 70)


def save_results(all_results: Dict[str, Dict[str, float]]):
    """Save results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        'timestamp': datetime.now().isoformat(),
        'k_standard': K_STANDARD,
        'results': all_results
    }

    output_file = RESULTS_DIR / 'knn_evaluation_results.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {output_file}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("k-NN Evaluation for Embedding Quality")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Load taxonomy
    print("Loading taxonomy...")
    taxonomy = load_taxonomy()

    # Create train/test split
    print("\nCreating train/test split...")
    train_mask, test_mask = create_train_test_split(taxonomy)

    # Load embeddings
    print("\nLoading embeddings...")
    all_results = {}

    # DINOv3 Frozen
    if DINOV3_FILE.exists():
        dinov3_emb = load_embeddings("DINOv3 Frozen", DINOV3_FILE)
        print("\nEvaluating DINOv3 Frozen (k=20)...")
        all_results['DINOv3 Frozen'] = evaluate_hierarchical_knn(
            dinov3_emb, taxonomy, train_mask, test_mask, k=K_STANDARD
        )
    else:
        print(f"WARNING: DINOv3 embeddings not found at {DINOV3_FILE}")

    # BioCLIP
    if BIOCLIP_FILE.exists():
        bioclip_emb = load_embeddings("BioCLIP", BIOCLIP_FILE)
        print("\nEvaluating BioCLIP (k=20)...")
        all_results['BioCLIP'] = evaluate_hierarchical_knn(
            bioclip_emb, taxonomy, train_mask, test_mask, k=K_STANDARD
        )
    else:
        print(f"WARNING: BioCLIP embeddings not found at {BIOCLIP_FILE}")

    # Print comparison table
    if all_results:
        print_knn_table(all_results)
        save_results(all_results)
    else:
        print("ERROR: No embeddings found to evaluate")


if __name__ == '__main__':
    main()
