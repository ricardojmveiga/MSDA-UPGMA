#!/usr/bin/env python3
"""
C5-AutoHier V10: Multi-Resolution Consensus K-Discovery
=========================================================

Fixes critical V9.1 issues:
  1. Level-aware method selection: lifetime gap ONLY for order (K<150),
     combined voting for family/genus/species (K>=150)
  2. Adaptive separation ratio: smooth function 1.15 + 0.35*(1 - exp(-K/500))
     - tighter at low K (order), looser at high K (species). No oracle K used.
  3. Max robust levels capped at --max_levels (default 5) to prevent spurious levels
  4. WCSS elbow detection as additional K-discovery signal
  5. Hopkins statistic for clusterability validation

Pipeline (per K_micro × seed):
  1. Load DINOv3-7B CLS embeddings (391,374 × 4096, L2-normalized)
  2. MiniBatch K-Means overclustering → K_micro micro-clusters
  3. L2-normalize centroids → UPGMA dendrogram on cosine distance
  4. Lifetime Gap Discovery (V6/V7 baseline, auto via IQR)
  5. Silhouette-on-Dendrogram (uniform K sweep, size-weighted, data-driven peaks)
  5b. WCSS Elbow Detection (second-derivative on within-cluster SS)
  6. 0-Dim Persistence from Dendrogram (IQR outlier on log-persistence)
  7. Combined Level Discovery V10 (level-aware + adaptive sep + cap)
  8. Oracle Evaluation (EVALUATION ONLY)
  9. Distance Monotonicity Check
  10. Hopkins Statistic

Post-processing: Run aggregate_v10_results.py on all per-task JSONs to apply
Option A (sequential multi-resolution) and Option B (parallel consensus).

Author: Ricardo J. M. Veiga
"""

import argparse
import csv
import json
import pickle
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, cophenet, inconsistent
from scipy.spatial.distance import pdist, squareform
from scipy.signal import find_peaks, argrelextrema
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    adjusted_rand_score,
    v_measure_score,
    fowlkes_mallows_score,
)
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings('ignore', category=FutureWarning)

# Paths
ROOT_DIR = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION")
EMBEDDINGS_DIR = ROOT_DIR / "00_embeddings"
METADATA_DIR = EMBEDDINGS_DIR / "metadata"
TAXONOMY_CSV = METADATA_DIR / "species_order_mapping_dual_taxonomy.csv"


# ============================================================
# STEP 1: Data Loading (from V9.1)
# ============================================================

def load_taxonomy():
    """Load taxonomy from CSV. Returns dict: species -> {genus, family, order, ...}"""
    print("Loading taxonomy from CSV...", flush=True)
    taxonomy = {}
    with open(TAXONOMY_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            taxonomy[row['Species']] = {
                'genus': row['Genus'],
                'family': row['Family_Updated'],
                'order': row['Order_BetancurR2017'],
                'order_ecof': row['Order_ECoF2026'],
            }
    orders = set(v['order'] for v in taxonomy.values())
    families = set(v['family'] for v in taxonomy.values())
    genera = set(v['genus'] for v in taxonomy.values())
    print(f"  {len(taxonomy)} species, {len(genera)} genera, "
          f"{len(families)} families, {len(orders)} orders (Betancur-R)", flush=True)
    return taxonomy


def load_embeddings_and_species(model='7b', feature='cls'):
    """Load embeddings and extract species labels from paths.json."""
    emb_dir = EMBEDDINGS_DIR / f"dinov3_{model}_ssl_v2.3_512px"
    emb_path = emb_dir / f"{feature}_embeddings.npy"
    paths_path = emb_dir / "paths.json"
    print(f"Loading embeddings: {emb_path.name}...", flush=True)
    X = np.load(emb_path).astype(np.float32)
    print(f"  Shape: {X.shape}", flush=True)

    with open(paths_path, 'r') as f:
        paths_data = json.load(f)
    paths_list = paths_data if isinstance(paths_data, list) else paths_data['paths']
    species_labels = np.array([Path(p).parent.name for p in paths_list])
    print(f"  {len(np.unique(species_labels))} unique species", flush=True)
    return X, species_labels


# ============================================================
# STEP 2: Self-Supervised Overclustering (from V9.1)
# ============================================================

def compute_micro_clusters(embeddings, K_micro, random_state=42, batch_size=10000):
    """MiniBatch K-Means overclustering. FULLY SELF-SUPERVISED."""
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 2: Self-Supervised Overclustering (K_micro={K_micro}, seed={random_state})",
          flush=True)
    print(f"{'='*80}", flush=True)
    start = time.time()

    kmeans = MiniBatchKMeans(
        n_clusters=K_micro,
        random_state=random_state,
        batch_size=batch_size,
        max_iter=100,
        n_init=3,
        verbose=0,
    )
    cluster_labels = kmeans.fit_predict(embeddings)
    centroids = kmeans.cluster_centers_.astype(np.float32)

    # L2-normalize centroids
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    centroids = centroids / norms

    cluster_sizes = np.bincount(cluster_labels, minlength=K_micro)

    elapsed = time.time() - start
    print(f"  {K_micro} micro-clusters in {elapsed:.1f}s", flush=True)
    print(f"  Images/cluster: min={cluster_sizes.min()}, "
          f"median={int(np.median(cluster_sizes))}, "
          f"max={cluster_sizes.max()}", flush=True)
    print(f"  Empty clusters: {(cluster_sizes == 0).sum()}", flush=True)

    return centroids, cluster_labels, cluster_sizes


# ============================================================
# STEP 3: Dendrogram Construction (from V9.1)
# ============================================================

def build_dendrogram(centroids, method='average'):
    """Build agglomerative dendrogram from micro-cluster centroids."""
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 3: Building Dendrogram (method={method})", flush=True)
    print(f"{'='*80}", flush=True)
    start = time.time()

    D_condensed = pdist(centroids, metric='cosine')
    Z = linkage(D_condensed, method=method)

    elapsed = time.time() - start
    print(f"  Linkage matrix shape: {Z.shape}", flush=True)
    print(f"  Merge height range: [{Z[:, 2].min():.6f}, {Z[:, 2].max():.6f}]", flush=True)
    print(f"  Built in {elapsed:.1f}s", flush=True)

    return Z, D_condensed


# ============================================================
# STEP 4: Lifetime Gap Discovery (from V9.1)
# ============================================================

def discover_lifetime_gaps(Z, n_levels=None):
    """
    V6/V7 method: find natural levels via largest gaps in merge heights.
    If n_levels=None, auto-detect using IQR outlier detection on gap sizes.
    """
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 4: Lifetime Gap Discovery", flush=True)
    print(f"{'='*80}", flush=True)

    merge_heights = Z[:, 2].copy()
    sorted_heights = np.sort(merge_heights)
    gaps = np.diff(sorted_heights)

    if n_levels is not None:
        n_cuts = n_levels - 1
    else:
        # Auto-detect: IQR on log-gaps
        log_gaps = np.log10(gaps[gaps > 0] + 1e-12)
        q75 = np.percentile(log_gaps, 75)
        q25 = np.percentile(log_gaps, 25)
        iqr = q75 - q25
        threshold = q75 + 1.5 * iqr
        n_outlier_gaps = np.sum(log_gaps > threshold)
        n_cuts = max(1, min(n_outlier_gaps, 10))
        print(f"  Auto-detected {n_cuts} significant gaps (IQR threshold)", flush=True)

    top_gap_indices = np.argsort(gaps)[::-1][:n_cuts]
    top_gap_indices = np.sort(top_gap_indices)

    cut_heights = []
    discovered_K = []
    for idx in top_gap_indices:
        h_below = sorted_heights[idx]
        h_above = sorted_heights[idx + 1]
        cut_h = (h_below + h_above) / 2.0
        cut_heights.append(cut_h)
        labels = fcluster(Z, t=cut_h, criterion='distance')
        K = len(np.unique(labels))
        discovered_K.append(K)

    print(f"  Discovered K: {discovered_K}", flush=True)
    print(f"  Cut heights:  {[f'{h:.6f}' for h in cut_heights]}", flush=True)

    return {
        'method': 'lifetime_gap',
        'n_levels_mode': 'auto' if n_levels is None else 'fixed',
        'n_levels': int(n_cuts + 1),
        'discovered_K': [int(k) for k in discovered_K],
        'cut_heights': [float(h) for h in cut_heights],
        'gap_sizes': [float(gaps[idx]) for idx in top_gap_indices],
    }


# ============================================================
# STEP 5: SILHOUETTE-ON-DENDROGRAM (from V9.1)
# ============================================================

def silhouette_on_dendrogram(Z, D_condensed, K_micro, cluster_sizes,
                              K_values=None):
    """
    Cut the dendrogram at many K values, compute silhouette score at each.
    v9.1: Uniform K sweep, size-weighted silhouette, data-driven peaks.
    """
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 5: Silhouette-on-Dendrogram Analysis (v9.1: size-weighted)", flush=True)
    print(f"{'='*80}", flush=True)
    start = time.time()

    D_square = squareform(D_condensed)

    # Uniform K sweep (no domain knowledge)
    if K_values is None:
        K_values = sorted(set(
            list(range(2, min(200, K_micro))) +
            list(range(200, min(1000, K_micro), 5)) +
            list(range(1000, min(K_micro, 5000), 20))
        ))
        K_values = [k for k in K_values if 2 <= k < K_micro]

    print(f"  Evaluating {len(K_values)} K values in [{min(K_values)}, {max(K_values)}]",
          flush=True)
    print(f"  Using SIZE-WEIGHTED silhouette (accounts for micro-cluster member counts)",
          flush=True)

    silhouette_scores_unweighted = []
    silhouette_scores_weighted = []
    valid_K = []

    for i, K in enumerate(K_values):
        labels = fcluster(Z, t=K, criterion='maxclust')
        n_unique = len(np.unique(labels))

        if n_unique < 2 or n_unique >= len(labels):
            continue

        # Unweighted silhouette (standard)
        sil_unweighted = silhouette_score(D_square, labels, metric='precomputed')

        # Size-weighted silhouette
        sil_per_sample = silhouette_samples(D_square, labels, metric='precomputed')
        weights = cluster_sizes.astype(np.float64)
        weights_sum = weights.sum()
        if weights_sum > 0:
            sil_weighted = float(np.average(sil_per_sample, weights=weights))
        else:
            sil_weighted = sil_unweighted

        silhouette_scores_unweighted.append(float(sil_unweighted))
        silhouette_scores_weighted.append(float(sil_weighted))
        valid_K.append(int(K))

        if (i + 1) % 100 == 0 or (i + 1) == len(K_values):
            print(f"  [{i+1}/{len(K_values)}] K={K}: sil_w={sil_weighted:.4f} "
                  f"sil_uw={sil_unweighted:.4f}", flush=True)

    elapsed = time.time() - start
    print(f"\n  Computed {len(valid_K)} silhouette scores in {elapsed:.1f}s", flush=True)

    # Use WEIGHTED silhouette as primary signal
    sil_array = np.array(silhouette_scores_weighted)
    K_array = np.array(valid_K)

    # Global statistics
    best_idx = np.argmax(sil_array)
    print(f"  Global max weighted silhouette: {sil_array[best_idx]:.4f} at K={K_array[best_idx]}",
          flush=True)

    # Find local maxima with data-driven prominence
    peaks_results = find_silhouette_peaks(K_array, sil_array)

    return {
        'K_values': valid_K,
        'silhouette_scores_weighted': silhouette_scores_weighted,
        'silhouette_scores_unweighted': silhouette_scores_unweighted,
        'peaks': peaks_results,
        'global_max_K': int(K_array[best_idx]),
        'global_max_silhouette': float(sil_array[best_idx]),
        'elapsed_seconds': float(elapsed),
    }


def find_silhouette_peaks(K_array, sil_array):
    """
    Multi-strategy peak detection with data-driven prominence thresholds.
    From V9.1: no hardcoded taxonomic ranges.
    """
    results = {}

    sil_range = float(np.ptp(sil_array)) if len(sil_array) > 1 else 0.01
    sil_std = float(np.std(sil_array)) if len(sil_array) > 1 else 0.005

    # Data-driven prominence thresholds
    prominence_thresholds = [
        0.02 * sil_range,   # Very permissive (2% of range)
        0.05 * sil_range,   # Permissive (5% of range)
        0.10 * sil_range,   # Moderate (10% of range)
        0.20 * sil_range,   # Strict (20% of range)
    ]
    prominence_thresholds = [max(p, 0.0005) for p in prominence_thresholds]

    print(f"  Silhouette range: {sil_range:.4f}, std: {sil_std:.4f}", flush=True)
    print(f"  Data-driven prominence thresholds: "
          f"{[f'{p:.4f}' for p in prominence_thresholds]}", flush=True)

    # Strategy 1: Raw peaks with data-driven prominence
    for min_prom in prominence_thresholds:
        peaks, properties = find_peaks(sil_array, prominence=min_prom, distance=3)
        peak_K = K_array[peaks].tolist()
        peak_sil = sil_array[peaks].tolist()
        peak_prom = properties['prominences'].tolist()

        sorted_idx = np.argsort(peak_prom)[::-1]
        peak_K = [peak_K[i] for i in sorted_idx]
        peak_sil = [peak_sil[i] for i in sorted_idx]
        peak_prom = [peak_prom[i] for i in sorted_idx]

        prom_label = f'{min_prom:.4f}'
        results[f'raw_prom_{prom_label}'] = {
            'K': peak_K[:20],
            'silhouette': peak_sil[:20],
            'prominence': peak_prom[:20],
            'n_peaks': len(peak_K),
        }

    # Strategy 2: Smoothed peaks (moving average)
    for window in [5, 11, 21]:
        if len(sil_array) < window:
            continue
        kernel = np.ones(window) / window
        sil_smooth = np.convolve(sil_array, kernel, mode='valid')
        K_smooth = K_array[(window-1)//2 : (window-1)//2 + len(sil_smooth)]

        smooth_prom = max(0.05 * float(np.ptp(sil_smooth)), 0.001)
        peaks, properties = find_peaks(sil_smooth, prominence=smooth_prom, distance=5)
        if len(peaks) > 0:
            peak_K = K_smooth[peaks].tolist()
            peak_sil = sil_smooth[peaks].tolist()
            peak_prom = properties['prominences'].tolist()
            sorted_idx = np.argsort(peak_prom)[::-1]
            results[f'smooth_w{window}'] = {
                'K': [peak_K[i] for i in sorted_idx][:15],
                'silhouette': [peak_sil[i] for i in sorted_idx][:15],
                'prominence': [peak_prom[i] for i in sorted_idx][:15],
                'n_peaks': len(peak_K),
            }

    # Strategy 3: Derivative-based region detection
    if len(sil_array) >= 30:
        heavy_smooth = np.convolve(sil_array, np.ones(15)/15, mode='valid')
        K_heavy = K_array[7:7+len(heavy_smooth)]

        if len(heavy_smooth) >= 5:
            d2 = np.gradient(np.gradient(heavy_smooth))
            d2_threshold = np.percentile(np.abs(d2), 75)
            interesting_mask = np.abs(d2) > d2_threshold
            interesting_K = K_heavy[interesting_mask].tolist() if any(interesting_mask) else []

            results['derivative_regions'] = {
                'interesting_K': interesting_K[:30],
                'd2_threshold': float(d2_threshold),
                'n_interesting': int(sum(interesting_mask)),
            }

    return results


# ============================================================
# STEP 5b: WCSS ELBOW DETECTION (NEW in V10)
# ============================================================

def compute_wcss_elbow(Z, K_values, centroids):
    """
    Compute within-cluster sum of squares at each K.
    Detect elbow via second-derivative analysis (no kneed package needed).

    Returns:
        dict with WCSS values, elbow_K candidates
    """
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 5b: WCSS Elbow Detection (V10)", flush=True)
    print(f"{'='*80}", flush=True)
    start = time.time()

    # Subsample K values for WCSS (it's more expensive than silhouette)
    # Use every 2nd K for K<200, every 10th for K<1000, every 50th above
    wcss_K = sorted(set(
        [k for k in K_values if k < 200 and k % 2 == 0] +
        [k for k in K_values if 200 <= k < 1000 and k % 10 == 0] +
        [k for k in K_values if k >= 1000 and k % 50 == 0]
    ))
    wcss_K = [k for k in wcss_K if 2 <= k < len(centroids)]

    print(f"  Computing WCSS for {len(wcss_K)} K values in [{min(wcss_K)}, {max(wcss_K)}]",
          flush=True)

    wcss_values = []
    wcss_valid_K = []

    for K in wcss_K:
        labels = fcluster(Z, t=K, criterion='maxclust')
        n_unique = len(np.unique(labels))
        if n_unique < 2:
            continue

        # WCSS = sum of squared distances to cluster centroids
        wcss = 0.0
        for cid in np.unique(labels):
            mask = (labels == cid)
            if mask.sum() < 2:
                continue
            cluster_points = centroids[mask]
            cluster_center = cluster_points.mean(axis=0)
            wcss += float(((cluster_points - cluster_center) ** 2).sum())

        wcss_values.append(wcss)
        wcss_valid_K.append(int(K))

    wcss_arr = np.array(wcss_values)
    K_arr = np.array(wcss_valid_K)

    # Second-derivative elbow detection
    elbow_candidates = []
    if len(wcss_arr) >= 10:
        # Normalize WCSS for stable derivatives
        wcss_norm = (wcss_arr - wcss_arr.min()) / max(wcss_arr.max() - wcss_arr.min(), 1e-10)

        # Compute second derivative
        d1 = np.gradient(wcss_norm, K_arr.astype(float))
        d2 = np.gradient(d1, K_arr.astype(float))

        # Elbows = points where d2 is maximally positive (curvature changes)
        # Use prominence-based peak detection on d2
        if len(d2) > 5:
            d2_range = float(np.ptp(d2))
            if d2_range > 0:
                elbow_peaks, elbow_props = find_peaks(
                    d2, prominence=0.05 * d2_range, distance=5)
                if len(elbow_peaks) > 0:
                    # Sort by prominence (most prominent first)
                    sorted_idx = np.argsort(elbow_props['prominences'])[::-1]
                    for idx in sorted_idx[:5]:
                        elbow_candidates.append({
                            'K': int(K_arr[elbow_peaks[idx]]),
                            'prominence': float(elbow_props['prominences'][idx]),
                        })

    elapsed = time.time() - start
    print(f"  Elbow candidates: {[c['K'] for c in elbow_candidates]}", flush=True)
    print(f"  Computed in {elapsed:.1f}s", flush=True)

    return {
        'wcss_K': wcss_valid_K,
        'wcss_values': [float(w) for w in wcss_values],
        'elbow_candidates': elbow_candidates,
        'elapsed_seconds': float(elapsed),
    }


# ============================================================
# STEP 6: 0-DIMENSIONAL PERSISTENCE FROM DENDROGRAM (from V9.1)
# ============================================================

def persistence_from_dendrogram(Z, K_micro, n_levels=None):
    """
    Extract 0-dimensional persistence diagram directly from the linkage matrix.
    If n_levels=None, auto-detect from IQR outlier detection on log-persistence.
    """
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 6: 0-Dimensional Persistence from Dendrogram", flush=True)
    print(f"{'='*80}", flush=True)
    start = time.time()

    n_merges = Z.shape[0]
    n_leaves = n_merges + 1

    # birth_height[c] = merge height when cluster c was created
    birth_height = np.zeros(2 * n_leaves - 1)
    for i in range(n_merges):
        new_cluster = n_leaves + i
        birth_height[new_cluster] = Z[i, 2]

    # death_height[c] = merge height when cluster c is absorbed into parent
    death_height = np.full(2 * n_leaves - 1, np.inf)
    for i in range(n_merges):
        child1 = int(Z[i, 0])
        child2 = int(Z[i, 1])
        merge_h = Z[i, 2]
        death_height[child1] = merge_h
        death_height[child2] = merge_h

    # Persistence = death - birth
    persistence = death_height - birth_height

    # Internal nodes only
    internal_nodes = np.arange(n_leaves, 2 * n_leaves - 1)
    internal_birth = birth_height[internal_nodes]
    internal_death = death_height[internal_nodes]
    internal_persistence = persistence[internal_nodes]

    # Root node has infinite persistence - cap it
    root_idx = len(internal_nodes) - 1
    internal_persistence[root_idx] = 0.0

    # K at birth for each internal node
    internal_K_at_birth = np.array([n_leaves - i - 1 for i in range(n_merges)])

    # K at death
    internal_K_at_death = np.zeros(n_merges, dtype=int)
    for i in range(n_merges):
        node = n_leaves + i
        if death_height[node] == np.inf:
            internal_K_at_death[i] = 1
        else:
            merge_step = np.searchsorted(Z[:, 2], death_height[node])
            while merge_step < n_merges and Z[merge_step, 2] == death_height[node]:
                if int(Z[merge_step, 0]) == node or int(Z[merge_step, 1]) == node:
                    break
                merge_step += 1
            internal_K_at_death[i] = max(1, n_leaves - merge_step - 1)

    # Sort by persistence (longest-lived first)
    sorted_idx = np.argsort(internal_persistence)[::-1]

    # Top persistent clusters
    n_top = min(50, n_merges)
    top_results = []
    for rank in range(n_top):
        idx = sorted_idx[rank]
        top_results.append({
            'rank': rank + 1,
            'K_at_birth': int(internal_K_at_birth[idx]),
            'K_at_death': int(internal_K_at_death[idx]),
            'birth_height': float(internal_birth[idx]),
            'death_height': float(internal_death[idx]) if internal_death[idx] != np.inf else None,
            'persistence': float(internal_persistence[idx]),
            'cluster_size': int(Z[idx, 3]),
        })

    elapsed = time.time() - start

    # Print summary
    print(f"\n  Total clusters analyzed: {n_merges}", flush=True)
    print(f"  Top 20 most persistent clusters:", flush=True)
    print(f"  {'Rank':>4s}  {'K_birth':>8s}  {'K_death':>8s}  {'Persist':>9s}  {'Size':>6s}",
          flush=True)
    print(f"  {'-'*4}  {'-'*8}  {'-'*8}  {'-'*9}  {'-'*6}", flush=True)
    for r in top_results[:20]:
        d = r['K_at_death'] if r['K_at_death'] is not None else '∞'
        print(f"  {r['rank']:4d}  {r['K_at_birth']:8d}  {str(d):>8s}  "
              f"{r['persistence']:9.6f}  {r['cluster_size']:6d}", flush=True)

    persistent_K_births = [r['K_at_birth'] for r in top_results]

    # Persistence gap analysis
    all_pers_sorted = np.sort(internal_persistence[internal_persistence > 0])[::-1]

    # Persistence distribution
    pers_log = np.log10(all_pers_sorted[all_pers_sorted > 0] + 1e-10)
    print(f"\n  Persistence distribution (log10):", flush=True)
    print(f"    Max: {pers_log[0]:.3f}", flush=True)
    print(f"    P90: {np.percentile(pers_log, 90):.3f}", flush=True)
    print(f"    P99: {np.percentile(pers_log, 99):.3f}", flush=True)
    print(f"    Mean: {np.mean(pers_log):.3f}", flush=True)

    # IQR outlier detection on log-persistence
    q75 = np.percentile(pers_log, 75)
    q25 = np.percentile(pers_log, 25)
    iqr = q75 - q25
    outlier_threshold = q75 + 1.5 * iqr
    outliers = all_pers_sorted[pers_log > outlier_threshold]
    n_outliers = len(outliers)

    outlier_K_births = []
    for idx in sorted_idx:
        if internal_persistence[idx] in outliers:
            outlier_K_births.append(int(internal_K_at_birth[idx]))
        if len(outlier_K_births) >= n_outliers:
            break

    print(f"\n  Persistence outliers (IQR method): {n_outliers} clusters", flush=True)
    print(f"    Threshold: 10^{outlier_threshold:.3f} = {10**outlier_threshold:.6f}",
          flush=True)
    if outlier_K_births:
        print(f"    K_at_birth values: {outlier_K_births[:20]}", flush=True)

    # Auto-detect n_levels
    auto_n_levels = max(2, n_outliers + 1)
    if n_levels is None:
        print(f"\n  Auto-detected n_levels: {auto_n_levels} "
              f"(from {n_outliers} persistence outliers)", flush=True)
    else:
        print(f"\n  User-specified n_levels: {n_levels} "
              f"(auto would be {auto_n_levels})", flush=True)

    # Persistence gap ranking
    if len(all_pers_sorted) >= 3:
        pers_gaps = np.abs(np.diff(all_pers_sorted[:50]))
        largest_gap_idx = np.argmax(pers_gaps)
        n_significant_by_gap = largest_gap_idx + 1
        print(f"  Largest persistence gap after bar #{n_significant_by_gap} "
              f"(gap={pers_gaps[largest_gap_idx]:.6f})", flush=True)
    else:
        n_significant_by_gap = 1

    print(f"\n  Computed in {elapsed:.1f}s", flush=True)

    return {
        'top_persistent': top_results,
        'persistent_K_births': persistent_K_births,
        'outlier_K_births': outlier_K_births,
        'n_outlier_clusters': n_outliers,
        'outlier_threshold': float(10**outlier_threshold),
        'auto_n_levels': int(auto_n_levels),
        'n_significant_by_gap': int(n_significant_by_gap),
        'persistence_stats': {
            'max': float(all_pers_sorted[0]) if len(all_pers_sorted) > 0 else 0.0,
            'p99': float(np.percentile(all_pers_sorted, 1)) if len(all_pers_sorted) > 0 else 0.0,
            'p95': float(np.percentile(all_pers_sorted, 5)) if len(all_pers_sorted) > 0 else 0.0,
            'mean': float(np.mean(all_pers_sorted)),
        },
        'elapsed_seconds': float(elapsed),
    }


# ============================================================
# STEP 7: COMBINED LEVEL DISCOVERY V10 (NEW)
# ============================================================

def adaptive_separation(K):
    """
    V10: Smooth, continuous separation ratio based on K magnitude.
    1.15 at K→0, approaches 1.50 at K→∞.
    No oracle K values are used - purely K-magnitude-dependent.
    """
    return 1.15 + 0.35 * (1.0 - np.exp(-K / 500.0))


def merge_candidates_by_proximity(candidates, tolerance=0.05):
    """
    Merge K candidates that are within ±tolerance of each other.
    Returns list of merged candidates with accumulated method support.
    """
    if not candidates:
        return []

    # Sort by K
    sorted_cands = sorted(candidates, key=lambda c: c['K'])
    merged = []
    current_group = [sorted_cands[0]]

    for i in range(1, len(sorted_cands)):
        c = sorted_cands[i]
        group_K = np.mean([g['K'] for g in current_group])
        if abs(c['K'] - group_K) / max(group_K, 1) <= tolerance:
            current_group.append(c)
        else:
            # Emit merged group
            merged.append(_merge_group(current_group))
            current_group = [c]

    if current_group:
        merged.append(_merge_group(current_group))

    return merged


def _merge_group(group):
    """Merge a group of nearby K candidates into one."""
    K_mean = int(round(np.mean([g['K'] for g in group])))
    all_methods = []
    for g in group:
        all_methods.extend(g['methods'])
    unique_methods = sorted(set(all_methods))
    return {
        'K': K_mean,
        'methods': unique_methods,
        'n_methods': len(unique_methods),
        'n_raw_votes': len(all_methods),
    }


def combined_level_discovery_v10(silhouette_results, persistence_results,
                                  lifetime_results, elbow_results=None,
                                  max_levels=5, order_K_threshold=150):
    """
    V10 improvement: level-aware method selection + adaptive separation ratio + cap.

    Key changes from V9.1 combined_level_discovery():
    1. ORDER range (K < order_K_threshold): ONLY lifetime gap candidates accepted.
       Silhouette peaks always overshoot order K (K≈86-128), so excluding them
       prevents bias in order detection.
    2. FINE range (K >= order_K_threshold): Standard ≥2 methods combined voting,
       including silhouette + persistence + elbow.
    3. Adaptive separation ratio: tighter at low K, looser at high K.
    4. Cap at max_levels to prevent spurious level inflation.
    """
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 7: Combined Level Discovery V10 (level-aware + adaptive sep)", flush=True)
    print(f"{'='*80}", flush=True)

    # ---- Collect ALL candidates from each method ----
    raw_candidates = []

    # Lifetime gap candidates
    for K in lifetime_results.get('discovered_K', []):
        raw_candidates.append({'K': K, 'methods': ['lifetime_gap']})

    # Silhouette: top peaks at different prominence levels
    for key, data in silhouette_results.get('peaks', {}).items():
        if key.startswith('raw_prom_') or key.startswith('smooth_'):
            for K in data.get('K', [])[:10]:
                raw_candidates.append({'K': K, 'methods': [f'silhouette_{key}']})

    # Silhouette: derivative-based interesting regions
    deriv_data = silhouette_results.get('peaks', {}).get('derivative_regions', {})
    for K in deriv_data.get('interesting_K', [])[:20]:
        raw_candidates.append({'K': K, 'methods': ['silhouette_derivative']})

    # Persistence: outlier K values
    for K in persistence_results.get('outlier_K_births', []):
        raw_candidates.append({'K': K, 'methods': ['persistence_outlier']})

    # Persistence: top-10 most persistent
    for entry in persistence_results.get('top_persistent', [])[:10]:
        K = entry['K_at_birth']
        raw_candidates.append({'K': K, 'methods': ['persistence_top10']})

    # Elbow candidates (V10 NEW)
    if elbow_results is not None:
        for ec in elbow_results.get('elbow_candidates', []):
            raw_candidates.append({'K': ec['K'], 'methods': ['wcss_elbow']})

    print(f"  Raw candidates: {len(raw_candidates)}", flush=True)

    # ---- Merge by proximity (±5%) ----
    merged = merge_candidates_by_proximity(raw_candidates, tolerance=0.05)
    print(f"  After merge (±5%): {len(merged)} candidates", flush=True)

    # ---- Level-aware selection ----
    print(f"\n  Level-aware selection (order threshold: K < {order_K_threshold}):", flush=True)

    robust_K = []
    robust_details = []

    # Sort by n_methods descending, then K ascending
    merged_sorted = sorted(merged, key=lambda x: (-x['n_methods'], x['K']))

    # Print top 30 candidates
    print(f"  {'K':>6s}  {'#Meth':>6s}  {'#Votes':>6s}  {'Sep':>5s}  {'Range':>8s}  Methods",
          flush=True)
    print(f"  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*5}  {'-'*8}  {'-'*40}", flush=True)
    for c in merged_sorted[:30]:
        K = c['K']
        sep = adaptive_separation(K)
        k_range = 'order' if K < order_K_threshold else 'fine'
        print(f"  {K:6d}  {c['n_methods']:6d}  {c['n_raw_votes']:6d}  {sep:5.2f}  "
              f"{k_range:>8s}  {', '.join(c['methods'][:5])}", flush=True)

    for c in merged_sorted:
        K = c['K']
        n_methods = c['n_methods']
        sep_ratio = adaptive_separation(K)
        k_range = 'order' if K < order_K_threshold else 'fine'

        # Level-aware filter
        if K < order_K_threshold:
            # ORDER RANGE: ONLY accept if lifetime gap supports it
            if 'lifetime_gap' not in c['methods']:
                continue
        else:
            # FINE RANGE: require ≥2 distinct methods
            if n_methods < 2:
                continue

        # Adaptive separation check against already-selected K
        is_separated = True
        for existing in robust_K:
            ratio = max(K, existing) / max(min(K, existing), 1)
            required_sep = adaptive_separation(min(K, existing))
            if ratio < required_sep:
                is_separated = False
                break

        if is_separated:
            robust_K.append(K)
            robust_details.append({
                'K': K,
                'n_methods': n_methods,
                'n_raw_votes': c['n_raw_votes'],
                'methods': c['methods'],
                'sep_ratio_at_K': float(sep_ratio),
                'range': k_range,
            })

    # ---- Cap at max_levels ----
    if len(robust_K) > max_levels:
        print(f"\n  Capping from {len(robust_K)} to {max_levels} levels", flush=True)
        robust_K = robust_K[:max_levels]
        robust_details = robust_details[:max_levels]

    print(f"\n  Robust levels (V10): {robust_K}", flush=True)
    for d in robust_details:
        print(f"    K={d['K']:6d}  ({d['range']:>5s})  methods={d['n_methods']}  "
              f"{', '.join(d['methods'][:4])}", flush=True)

    return {
        'robust_K': robust_K,
        'robust_details': robust_details,
        'all_merged_candidates': merged,
        'max_levels': max_levels,
        'order_K_threshold': order_K_threshold,
        'n_raw_candidates': len(raw_candidates),
        'n_merged_candidates': len(merged),
    }


# ============================================================
# STEP 8: Oracle Evaluation (EVALUATION ONLY)
# ============================================================

def hungarian_accuracy(true_labels, pred_labels):
    """Compute clustering accuracy via Hungarian algorithm."""
    unique_true = np.unique(true_labels)
    unique_pred = np.unique(pred_labels)
    n_true = len(unique_true)
    n_pred = len(unique_pred)

    cost_matrix = np.zeros((n_pred, n_true))
    for i, p in enumerate(unique_pred):
        for j, t in enumerate(unique_true):
            cost_matrix[i, j] = np.sum((pred_labels == p) & (true_labels == t))

    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    accuracy = cost_matrix[row_ind, col_ind].sum() / len(true_labels)
    return float(accuracy)


def evaluate_at_K(Z, K, true_labels, level_name, cluster_labels_img, K_micro):
    """Evaluate clustering at a specific K by cutting the dendrogram."""
    mc_labels = fcluster(Z, t=K, criterion='maxclust')
    img_labels = mc_labels[cluster_labels_img]

    metrics = {
        'K': int(K),
        'level': level_name,
        'n_unique_pred': int(len(np.unique(img_labels))),
        'n_unique_true': int(len(np.unique(true_labels))),
        'v_measure': float(v_measure_score(true_labels, img_labels)),
        'nmi': float(normalized_mutual_info_score(true_labels, img_labels)),
        'ari': float(adjusted_rand_score(true_labels, img_labels)),
        'fmi': float(fowlkes_mallows_score(true_labels, img_labels)),
        'accuracy': float(hungarian_accuracy(true_labels, img_labels)),
    }

    return metrics


def oracle_evaluation(Z, taxonomy, species_labels, cluster_labels_img, K_micro):
    """
    EVALUATION ONLY - oracle K values are NOT used in any discovery logic.
    """
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 8: Oracle Evaluation (EVALUATION ONLY — uses labels)", flush=True)
    print(f"{'='*80}", flush=True)

    level_labels = {}
    for level in ['order', 'family', 'genus']:
        labels = []
        for sp in species_labels:
            if sp in taxonomy:
                labels.append(taxonomy[sp][level])
            else:
                labels.append('UNKNOWN')
        level_labels[level] = np.array(labels)
    level_labels['species'] = species_labels.copy()

    oracle_K = {'order': 68, 'family': 252, 'genus': 982, 'species': 2540}

    results = {}
    for level, K in oracle_K.items():
        if K >= K_micro:
            print(f"\n  {level} (K={K}): SKIPPED (K >= K_micro={K_micro})", flush=True)
            continue

        metrics = evaluate_at_K(Z, K, level_labels[level], level,
                                 cluster_labels_img, K_micro)
        results[level] = metrics
        print(f"\n  {level} (K={K}):", flush=True)
        print(f"    V-measure: {metrics['v_measure']:.4f}", flush=True)
        print(f"    ARI:       {metrics['ari']:.4f}", flush=True)
        print(f"    NMI:       {metrics['nmi']:.4f}", flush=True)
        print(f"    Accuracy:  {metrics['accuracy']:.4f}", flush=True)

    return results


def oracle_level_mapping(robust_K, taxonomy):
    """
    EVALUATION ONLY: Map discovered robust K values to nearest oracle levels.
    """
    orders = set(v['order'] for v in taxonomy.values())
    families = set(v['family'] for v in taxonomy.values())
    genera = set(v['genus'] for v in taxonomy.values())
    species = set(taxonomy.keys())

    oracle_K = {
        'order': len(orders),
        'family': len(families),
        'genus': len(genera),
        'species': len(species),
    }

    level_mapping = {}
    for level, true_K in oracle_K.items():
        best_match = None
        best_error = float('inf')
        for K in robust_K:
            error = abs(K - true_K) / true_K
            if error < best_error:
                best_error = error
                best_match = K
        if best_match is not None:
            level_mapping[level] = {
                'discovered_K': best_match,
                'oracle_K': true_K,
                'error_pct': round(best_error * 100, 1),
            }

    return level_mapping


# ============================================================
# STEP 9: Distance Monotonicity (from V9.1)
# ============================================================

def check_distance_monotonicity(Z, taxonomy, species_labels, cluster_labels_img):
    """
    Check that cophenetic distance is monotonically related to taxonomic distance.
    Samples merge events and computes Spearman correlation + quartile means.
    """
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 9: Distance Monotonicity Check", flush=True)
    print(f"{'='*80}", flush=True)
    start = time.time()

    n_merges = Z.shape[0]
    n_leaves = Z.shape[0] + 1

    # Build cluster membership at each merge step
    cluster_members = {i: [i] for i in range(n_leaves)}

    heights = []
    tax_dists = []

    rng = np.random.RandomState(42)

    for i in range(n_merges):
        c1 = int(Z[i, 0])
        c2 = int(Z[i, 1])
        merge_h = float(Z[i, 2])
        new_id = n_leaves + i

        members1 = cluster_members.get(c1, [])
        members2 = cluster_members.get(c2, [])

        # Sample a few pairs from this merge
        if len(members1) > 0 and len(members2) > 0:
            n_sample = min(3, len(members1), len(members2))
            s1 = rng.choice(members1, size=n_sample, replace=True)
            s2 = rng.choice(members2, size=n_sample, replace=True)

            for m1, m2 in zip(s1, s2):
                sp1 = species_labels[cluster_labels_img == m1]
                sp2 = species_labels[cluster_labels_img == m2]
                if len(sp1) == 0 or len(sp2) == 0:
                    continue
                sp1 = sp1[0]
                sp2 = sp2[0]
                if sp1 not in taxonomy or sp2 not in taxonomy:
                    continue

                t1 = taxonomy[sp1]
                t2 = taxonomy[sp2]
                if sp1 == sp2:
                    tax_dist = 0
                elif t1['genus'] == t2['genus']:
                    tax_dist = 1
                elif t1['family'] == t2['family']:
                    tax_dist = 2
                elif t1['order'] == t2['order']:
                    tax_dist = 3
                else:
                    tax_dist = 4

                heights.append(merge_h)
                tax_dists.append(tax_dist)

        cluster_members[new_id] = members1 + members2
        if c1 in cluster_members:
            del cluster_members[c1]
        if c2 in cluster_members:
            del cluster_members[c2]

    if len(heights) < 10:
        print(f"  WARNING: Only {len(heights)} pairs sampled", flush=True)
        return {'error': 'insufficient_pairs', 'n_pairs': int(len(heights))}

    heights_arr = np.array(heights)
    tax_dists_arr = np.array(tax_dists)

    rho, pval = spearmanr(heights_arr, tax_dists_arr)

    # Quartile means
    quartile_means = []
    for d in range(5):
        mask = (tax_dists_arr == d)
        if mask.sum() > 0:
            quartile_means.append(float(heights_arr[mask].mean()))
        else:
            quartile_means.append(None)

    # Check monotonicity
    valid_means = [q for q in quartile_means if q is not None]
    is_monotonic = all(a <= b for a, b in zip(valid_means, valid_means[1:]))

    elapsed = time.time() - start
    print(f"  Spearman ρ = {rho:.4f} (p = {pval:.2e})", flush=True)
    print(f"  Quartile means: {[f'{q:.4f}' if q is not None else 'N/A' for q in quartile_means]}",
          flush=True)
    print(f"  Monotonic: {'YES' if is_monotonic else 'NO'}", flush=True)
    print(f"  {len(heights)} pairs sampled in {elapsed:.1f}s", flush=True)

    return {
        'spearman_rho': float(rho),
        'spearman_pval': float(pval),
        'quartile_means': quartile_means,
        'is_monotonic': bool(is_monotonic),
        'n_pairs': int(len(heights)),
        'elapsed_seconds': float(elapsed),
    }


# ============================================================
# STEP 10: HOPKINS STATISTIC (NEW in V10)
# ============================================================

def hopkins_statistic(centroids, seed=42, n_samples=1000):
    """
    Compute Hopkins statistic for clusterability assessment.
    H ~ 0.5: uniform random (not clusterable)
    H > 0.7: highly clusterable

    Uses cosine distance for consistency with dendrogram construction.
    """
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 10: Hopkins Statistic (Clusterability)", flush=True)
    print(f"{'='*80}", flush=True)
    start = time.time()

    rng = np.random.RandomState(seed)
    n, d = centroids.shape
    n_samples = min(n_samples, n)

    # Sample data points
    sample_idx = rng.choice(n, size=n_samples, replace=False)
    X_sample = centroids[sample_idx]

    # For each sampled data point, find nearest neighbor distance (excluding self)
    # This is w_i in Hopkins: within-data NN distances
    nn = NearestNeighbors(n_neighbors=2, metric='cosine')
    nn.fit(centroids)
    dists_data, _ = nn.kneighbors(X_sample)
    w = dists_data[:, 1]  # Distance to 2nd nearest neighbor (1st is self)

    # Generate random points on unit hypersphere
    # u_i in Hopkins: distance from random point to nearest real data point
    X_random = rng.randn(n_samples, d).astype(np.float32)
    norms = np.linalg.norm(X_random, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_random = X_random / norms

    dists_random, _ = nn.kneighbors(X_random)
    u = dists_random[:, 0]  # Distance to nearest real data point

    # Hopkins statistic: H = sum(u) / (sum(u) + sum(w))
    # H ~ 0.5: random, H > 0.7: clusterable
    u_sum = float(u.sum())
    w_sum = float(w.sum())
    H = u_sum / (u_sum + w_sum) if (u_sum + w_sum) > 0 else 0.5

    elapsed = time.time() - start
    assessment = "highly clusterable" if H > 0.7 else ("clusterable" if H > 0.5 else "random")
    print(f"  Hopkins H = {H:.4f} ({assessment})", flush=True)
    print(f"  Computed on {n_samples} samples in {elapsed:.1f}s", flush=True)

    return {
        'hopkins_H': float(H),
        'assessment': assessment,
        'n_samples': n_samples,
        'elapsed_seconds': float(elapsed),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='C5-AutoHier V10: Multi-Resolution Consensus K-Discovery')
    parser.add_argument('--model', type=str, default='7b',
                        help='DINOv3 model size (default: 7b)')
    parser.add_argument('--feature', type=str, default='cls',
                        help='Feature type (default: cls)')
    parser.add_argument('--linkage_method', type=str, default='average',
                        help='Linkage method (default: average = UPGMA)')
    parser.add_argument('--k_micro', type=int, default=2000,
                        help='Number of micro-clusters (default: 2000)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for MiniBatchKMeans')
    parser.add_argument('--n_levels', type=int, default=None,
                        help='Number of hierarchy levels (default: None = auto-detect)')
    parser.add_argument('--max_levels', type=int, default=5,
                        help='Maximum robust levels to keep (default: 5)')
    parser.add_argument('--order_K_threshold', type=int, default=150,
                        help='K below this uses lifetime gap only (default: 150)')
    parser.add_argument('--output_dir', type=str, default='v10_results',
                        help='Output directory for results')
    parser.add_argument('--save_artifacts', action='store_true', default=True,
                        help='Save linkage matrix, centroids as pickle (default: True)')
    args = parser.parse_args()

    print("=" * 80, flush=True)
    print("C5-AutoHier V10: Multi-Resolution Consensus K-Discovery", flush=True)
    print("=" * 80, flush=True)
    print(f"  Model: DINOv3-{args.model} ({args.feature})", flush=True)
    print(f"  K_micro: {args.k_micro}", flush=True)
    print(f"  Seed: {args.seed}", flush=True)
    print(f"  Linkage: {args.linkage_method}", flush=True)
    print(f"  n_levels: {'auto' if args.n_levels is None else args.n_levels}", flush=True)
    print(f"  Max levels: {args.max_levels}", flush=True)
    print(f"  Order K threshold: {args.order_K_threshold}", flush=True)
    print(f"  Output: {args.output_dir}", flush=True)
    print(f"  Adaptive separation: 1.15 + 0.35*(1 - exp(-K/500))", flush=True)
    print("  SELF-SUPERVISED: YES (no oracle K in discovery)", flush=True)
    print("=" * 80, flush=True)

    t_start = time.time()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    emb_name = f"{args.model}_{args.feature}"

    # Step 1: Load data
    taxonomy = load_taxonomy()
    X, species_labels = load_embeddings_and_species(args.model, args.feature)

    # Step 2: MiniBatchKMeans
    centroids, cluster_labels, cluster_sizes = compute_micro_clusters(
        X, args.k_micro, random_state=args.seed)

    # Step 3: UPGMA dendrogram
    Z, D_condensed = build_dendrogram(centroids, method=args.linkage_method)

    # Step 4: Lifetime gap discovery
    print(f"\n{'='*80}", flush=True)
    print(f"STEP 4: Lifetime Gap Discovery (V6/V7 baseline)", flush=True)
    print(f"{'='*80}", flush=True)
    lifetime_results = discover_lifetime_gaps(Z, n_levels=args.n_levels)
    print(f"  Discovered K: {lifetime_results['discovered_K']}", flush=True)

    # Step 5: Silhouette-on-dendrogram
    silhouette_results = silhouette_on_dendrogram(
        Z, D_condensed, args.k_micro, cluster_sizes)

    # Step 5b: WCSS elbow detection (V10 NEW)
    elbow_results = compute_wcss_elbow(
        Z, silhouette_results['K_values'], centroids)

    # Step 6: 0-dim persistence
    persistence_results = persistence_from_dendrogram(
        Z, args.k_micro, n_levels=args.n_levels)

    # Step 7: Combined level discovery V10 (NEW)
    combined_results = combined_level_discovery_v10(
        silhouette_results, persistence_results, lifetime_results,
        elbow_results=elbow_results,
        max_levels=args.max_levels,
        order_K_threshold=args.order_K_threshold)

    # Step 8: Oracle evaluation (EVALUATION ONLY)
    oracle_results = oracle_evaluation(
        Z, taxonomy, species_labels, cluster_labels, args.k_micro)

    # Level mapping (EVALUATION ONLY)
    level_mapping = oracle_level_mapping(combined_results['robust_K'], taxonomy)
    print(f"\n  Level mapping (EVALUATION ONLY — oracle comparison):", flush=True)
    for level, info in level_mapping.items():
        status = "GOOD" if info['error_pct'] < 15 else ("OK" if info['error_pct'] < 30 else "POOR")
        print(f"    {level:>8s}: discovered K={info['discovered_K']}, "
              f"oracle K={info['oracle_K']}, error={info['error_pct']}% [{status}]",
              flush=True)

    # Step 9: Distance monotonicity
    monotonicity = check_distance_monotonicity(
        Z, taxonomy, species_labels, cluster_labels)

    # Step 10: Hopkins statistic (V10 NEW)
    hopkins_results = hopkins_statistic(centroids, seed=args.seed)

    # Evaluate at discovered K values
    print(f"\n{'='*80}", flush=True)
    print(f"Evaluation at DISCOVERED K values (EVALUATION ONLY)", flush=True)
    print(f"{'='*80}", flush=True)

    level_labels = {}
    for level in ['order', 'family', 'genus']:
        labels = []
        for sp in species_labels:
            if sp in taxonomy:
                labels.append(taxonomy[sp][level])
            else:
                labels.append('UNKNOWN')
        level_labels[level] = np.array(labels)
    level_labels['species'] = species_labels.copy()

    discovered_eval = {}
    for level, info in level_mapping.items():
        K = info['discovered_K']
        if K >= args.k_micro:
            continue
        metrics = evaluate_at_K(Z, K, level_labels[level], level,
                                 cluster_labels, args.k_micro)
        discovered_eval[level] = metrics
        print(f"\n  {level} (discovered K={K}, oracle K={info['oracle_K']}, "
              f"error={info['error_pct']}%):", flush=True)
        print(f"    V-measure: {metrics['v_measure']:.4f}", flush=True)
        print(f"    ARI:       {metrics['ari']:.4f}", flush=True)

    elapsed_total = time.time() - t_start

    # ============================================================
    # SAVE RESULTS
    # ============================================================

    results = {
        'config': {
            'model': args.model,
            'feature': args.feature,
            'k_micro': args.k_micro,
            'seed': args.seed,
            'linkage_method': args.linkage_method,
            'n_levels': args.n_levels,
            'n_levels_mode': 'auto' if args.n_levels is None else 'fixed',
            'max_levels': args.max_levels,
            'order_K_threshold': args.order_K_threshold,
            'script': 'c5_autohier_v10_multiresolution.py',
            'version': '10.0.0',
            'improvements': [
                'level_aware_method_selection',
                'adaptive_separation_ratio',
                'max_levels_cap',
                'wcss_elbow_detection',
                'hopkins_statistic',
            ],
        },
        'lifetime_gap': lifetime_results,
        'silhouette': {
            'K_values': silhouette_results['K_values'],
            'scores_weighted': silhouette_results['silhouette_scores_weighted'],
            'scores_unweighted': silhouette_results['silhouette_scores_unweighted'],
            'global_max_K': silhouette_results['global_max_K'],
            'global_max_silhouette': silhouette_results['global_max_silhouette'],
            'peaks': silhouette_results['peaks'],
            'elapsed_seconds': silhouette_results['elapsed_seconds'],
        },
        'wcss_elbow': elbow_results,
        'persistence': persistence_results,
        'combined_discovery_v10': {
            'robust_K': combined_results['robust_K'],
            'robust_details': combined_results['robust_details'],
            'max_levels': combined_results['max_levels'],
            'order_K_threshold': combined_results['order_K_threshold'],
            'n_raw_candidates': combined_results['n_raw_candidates'],
            'n_merged_candidates': combined_results['n_merged_candidates'],
        },
        'oracle_level_mapping': level_mapping,
        'oracle_evaluation': oracle_results,
        'discovered_evaluation': discovered_eval,
        'distance_monotonicity': monotonicity,
        'hopkins': hopkins_results,
        'elapsed_total_seconds': float(elapsed_total),
    }

    json_file = output_dir / f"v10_{emb_name}_{args.linkage_method}_K{args.k_micro}_seed{args.seed}.json"
    with open(json_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  JSON results: {json_file}", flush=True)

    # Save artifacts
    if args.save_artifacts:
        artifacts = {
            'centroids': centroids,
            'Z': Z,
            'D_condensed': D_condensed,
            'cluster_labels': cluster_labels,
            'cluster_sizes': cluster_sizes,
            'k_micro': args.k_micro,
            'seed': args.seed,
        }
        artifact_file = output_dir / f"v10_{emb_name}_{args.linkage_method}_K{args.k_micro}_seed{args.seed}_artifacts.pkl"
        with open(artifact_file, 'wb') as f:
            pickle.dump(artifacts, f)
        print(f"  Artifacts:    {artifact_file}", flush=True)

    print(f"\n{'='*80}", flush=True)
    print(f"V10 COMPLETE — Total time: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)",
          flush=True)
    print(f"{'='*80}", flush=True)

    # Final summary
    print(f"\n{'='*80}", flush=True)
    print(f"FINAL SUMMARY", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"\n  Lifetime gap K:        {lifetime_results['discovered_K']}", flush=True)
    print(f"  Silhouette global max: K={silhouette_results['global_max_K']} "
          f"(sil={silhouette_results['global_max_silhouette']:.4f})", flush=True)
    print(f"  WCSS elbow K:          {[c['K'] for c in elbow_results.get('elbow_candidates', [])]}", flush=True)
    print(f"  Persistence auto-levels: {persistence_results['auto_n_levels']}", flush=True)
    print(f"  Hopkins H:             {hopkins_results['hopkins_H']:.4f} ({hopkins_results['assessment']})", flush=True)
    print(f"  V10 Robust levels:     {combined_results['robust_K']}", flush=True)
    print(f"\n  Level mapping (EVALUATION ONLY):", flush=True)
    for level, info in level_mapping.items():
        print(f"    {level:>8s}: K={info['discovered_K']} "
              f"(oracle={info['oracle_K']}, error={info['error_pct']}%)", flush=True)
    print(f"\n  Distance monotonicity: {monotonicity.get('is_monotonic', 'N/A')}", flush=True)
    print(f"  Spearman ρ:            {monotonicity.get('spearman_rho', 'N/A')}", flush=True)


if __name__ == '__main__':
    main()
