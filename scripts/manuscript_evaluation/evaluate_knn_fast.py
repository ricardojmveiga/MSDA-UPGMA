#!/usr/bin/env python3
"""
Fast k-NN Evaluation for Embedding Quality
==========================================

Uses FAISS for fast approximate nearest neighbor search.
Computes k-NN accuracy at each taxonomic level.

Usage:
    python evaluate_knn_fast.py

Author: Ricardo Veiga
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import json
from datetime import datetime

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    print("WARNING: FAISS not available, using sklearn (slower)")
    from sklearn.neighbors import NearestNeighbors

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
K_STANDARD = 20


# =============================================================================
# DATA LOADING
# =============================================================================

def load_taxonomy() -> pd.DataFrame:
    """Load taxonomy table."""
    df = pd.read_csv(TAXONOMY_FILE)
    print(f"Taxonomy loaded: {len(df):,} samples, {df['species'].nunique()} species")
    return df


def load_embeddings(name: str, path: Path) -> np.ndarray:
    """Load, validate, and normalize embeddings."""
    emb = np.load(path).astype(np.float32)
    print(f"{name}: {emb.shape}")

    # L2 normalize for cosine similarity via inner product
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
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
# k-NN EVALUATION (FAST)
# =============================================================================

def evaluate_knn_faiss(
    embeddings: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    k: int = 20
) -> float:
    """Compute k-NN accuracy using FAISS (fast)."""

    train_emb = embeddings[train_mask].astype(np.float32)
    train_labels = labels[train_mask]
    test_emb = embeddings[test_mask].astype(np.float32)
    test_labels = labels[test_mask]

    d = train_emb.shape[1]
    k_actual = min(k, len(train_emb))

    # Build FAISS index (inner product = cosine similarity for normalized vectors)
    index = faiss.IndexFlatIP(d)
    index.add(train_emb)

    # Query
    _, indices = index.search(test_emb, k_actual)

    # Majority voting
    correct = 0
    for i, neighbor_idx in enumerate(indices):
        neighbor_labels = train_labels[neighbor_idx]
        pred = Counter(neighbor_labels).most_common(1)[0][0]
        if pred == test_labels[i]:
            correct += 1

    return correct / len(test_labels)


def evaluate_knn_sklearn(
    embeddings: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    k: int = 20
) -> float:
    """Compute k-NN accuracy using sklearn (fallback)."""

    train_emb = embeddings[train_mask]
    train_labels = labels[train_mask]
    test_emb = embeddings[test_mask]
    test_labels = labels[test_mask]

    k_actual = min(k, len(train_emb))

    # Use euclidean on normalized vectors = cosine similarity
    knn = NearestNeighbors(n_neighbors=k_actual, metric='euclidean', algorithm='auto')
    knn.fit(train_emb)

    _, indices = knn.kneighbors(test_emb)

    # Majority voting
    correct = 0
    for i, neighbor_idx in enumerate(indices):
        neighbor_labels = train_labels[neighbor_idx]
        pred = Counter(neighbor_labels).most_common(1)[0][0]
        if pred == test_labels[i]:
            correct += 1

    return correct / len(test_labels)


def evaluate_hierarchical_knn(
    embeddings: np.ndarray,
    taxonomy: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    k: int = 20
) -> Dict[str, float]:
    """Evaluate k-NN accuracy at each taxonomic level."""

    eval_fn = evaluate_knn_faiss if HAS_FAISS else evaluate_knn_sklearn

    results = {}

    for level in LEVELS:
        # Encode labels
        le = LabelEncoder()
        labels = le.fit_transform(taxonomy[level].values)
        n_classes = len(le.classes_)

        # Use min(k, n_classes) for this level
        k_level = min(k, n_classes)

        acc = eval_fn(embeddings, labels, train_mask, test_mask, k=k_level)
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
        'backend': 'faiss' if HAS_FAISS else 'sklearn',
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
    print("k-NN Evaluation for Embedding Quality (Fast)")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Backend: {'FAISS' if HAS_FAISS else 'sklearn'}")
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
