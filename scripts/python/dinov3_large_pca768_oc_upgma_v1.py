#!/usr/bin/env python3
"""
DINOv3-Large PCA-768 OC-UPGMA Evaluation v1
=============================================

Projects DINOv3-Large 1024D CLS embeddings to 768D via PCA (StandardScaler +
PCA + L2-normalize), then runs the IDENTICAL OC-UPGMA pipeline used in
dinov3_large_oc_upgma_evaluation_v1.py.

PURPOSE: Dimensionality-matched comparison with BioCLIP-2 (768D).
  - DINOv3-Large full:     ViT-L/14, 304M params, 1024-dim CLS (SSL)
  - DINOv3-Large PCA-768:  ViT-L/14, 304M params, 768-dim PCA (SSL)  <-- this script
  - BioCLIP-2:             ViT-L/14, 304M params, 768-dim CLS (CLIP)

The PCA projection removes only 25% of dimensions. If DINOv3-Large PCA-768
still outperforms BioCLIP-2 768D, the advantage is due to SSL training quality,
not raw embedding dimensionality.

Pre-processing (applied once, before seeds loop):
  1. Load raw embeddings  (391,374 x 1024, float32)
  2. StandardScaler       (zero-center; PCA assumes zero mean)
  3. PCA -> 768D          (sklearn, no random_state needed - deterministic for n_components < n_features)
  4. L2-normalize         (required before cosine-based pipeline)

Pipeline per seed (identical to dinov3_large_oc_upgma_evaluation_v1.py):
  1. MiniBatch K-Means (K_micro=5000, batch_size=10000, max_iter=300)
  2. L2-normalize centroids
  3. Pairwise cosine distance on centroids  (pdist, metric='cosine')
  4. UPGMA linkage  (method='average')
  5. Cut dendrogram at oracle K per level
  6. Compute NMI/ARI at all 4 taxonomic levels
  7. Checkpoint after every seed; save final JSON

Seeds: 42, 123, 456, 789, 2024  (same as DINOv3-7B and BioCLIP-2 evaluations)

Oracle K (Betancur-R 2017 / Family_Updated):
  Order=68, Family=252, Genus=982, Species=2540

Output: dinov3_large_results/dinov3_large_pca768_oc_upgma_v1.json

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import csv
import json
import os
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings")

# DINOv3-Large embeddings (1024D)
EMBEDDINGS_PATH = BASE / "dinov3_large_ssl_v2.3_512px" / "cls_embeddings.npy"
# paths.json from DINOv3-7B - same image ordering across all models
PATHS_JSON = BASE / "dinov3_7b_ssl_v2.3_512px" / "paths.json"
TAXONOMY_CSV = BASE / "metadata" / "species_order_mapping_dual_taxonomy.csv"

OUTPUT_DIR = BASE / "dinov3_large_results"
OUTPUT_JSON = OUTPUT_DIR / "dinov3_large_pca768_oc_upgma_v1.json"
CHECKPOINT_JSON = OUTPUT_DIR / "dinov3_large_pca768_oc_upgma_v1_checkpoint.json"

# PCA target dimension - must match BioCLIP-2 embedding dimension exactly
PCA_DIM = 768

# Overclustering resolution - IDENTICAL to DINOv3-7B and BioCLIP-2 evaluations
K_MICRO = 5000
MBKM_BATCH_SIZE = 10000
MBKM_MAX_ITER = 300

# Oracle K values (dual-taxonomy)
ORACLE_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}

# Seeds - IDENTICAL to DINOv3-7B and BioCLIP-2 evaluations
SEEDS = [42, 123, 456, 789, 2024]

# Taxonomic levels in coarse-to-fine order
LEVELS = ["order", "family", "genus", "species"]

# Taxonomy CSV columns
COL_SPECIES = "Species"
COL_GENUS = "Genus"
COL_FAMILY = "Family_Updated"
COL_ORDER = "Order_BetancurR2017"

# Input embedding dimension (DINOv3-Large CLS)
EXPECTED_RAW_DIM = 1024


# ============================================================================
# DATA LOADING
# ============================================================================

def load_taxonomy():
    """Load taxonomy CSV. Returns dict: species_name -> {genus, family, order}."""
    print("\nLoading taxonomy...", flush=True)
    taxonomy = {}
    with open(TAXONOMY_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            species = row[COL_SPECIES]
            taxonomy[species] = {
                "genus": row[COL_GENUS],
                "family": row[COL_FAMILY],
                "order": row[COL_ORDER],
            }
    n_genera = len({v["genus"] for v in taxonomy.values()})
    n_families = len({v["family"] for v in taxonomy.values()})
    n_orders = len({v["order"] for v in taxonomy.values()})
    print(
        f"  {len(taxonomy)} species, {n_genera} genera, "
        f"{n_families} families, {n_orders} orders (Betancur-R)",
        flush=True,
    )
    return taxonomy


def load_ground_truth(taxonomy):
    """
    Load paths.json and build integer ground-truth arrays for each level.
    Returns: gt_int (dict of arrays), label_maps (dict), species_from_path (list)
    """
    print("\nLoading image paths and building ground-truth labels...", flush=True)
    t0 = time.time()

    with open(PATHS_JSON) as f:
        raw = json.load(f)
    paths_list = raw if isinstance(raw, list) else raw["paths"]
    N = len(paths_list)
    print(f"  {N:,} images", flush=True)

    label_maps = {level: {} for level in LEVELS}
    gt_raw = {level: [] for level in LEVELS}
    species_from_path = []
    n_missing = 0

    for path in paths_list:
        species = Path(path).parent.name
        species_from_path.append(species)

        if species not in taxonomy:
            n_missing += 1
            for level in LEVELS:
                gt_raw[level].append("__MISSING__")
            continue

        taxon = taxonomy[species]
        gt_raw["species"].append(species)
        gt_raw["genus"].append(taxon["genus"])
        gt_raw["family"].append(taxon["family"])
        gt_raw["order"].append(taxon["order"])

    if n_missing > 0:
        print(f"  WARNING: {n_missing} images have species not in taxonomy CSV", flush=True)

    gt_int = {}
    for level in LEVELS:
        names = gt_raw[level]
        encoder = {}
        encoded = np.empty(N, dtype=np.int32)
        for i, name in enumerate(names):
            if name not in encoder:
                encoder[name] = len(encoder)
            encoded[i] = encoder[name]
        gt_int[level] = encoded
        label_maps[level] = encoder
        n_unique = len(encoder)
        print(f"  {level:10s}: {n_unique} unique labels", flush=True)

    elapsed = time.time() - t0
    print(f"  Ground truth built in {elapsed:.1f}s", flush=True)
    return gt_int, label_maps, species_from_path


def load_and_project_embeddings():
    """
    Load DINOv3-Large embeddings (391,374 x 1024) and project to 768D via PCA.

    Steps:
      1. Load raw float32 array
      2. StandardScaler (zero-center; unit variance - required before PCA)
      3. PCA to PCA_DIM=768 components
      4. L2-normalize projected embeddings

    Returns: X_pca (391,374 x 768, float32), pca_explained_var_ratio (float)
    """
    print(f"\nLoading DINOv3-Large embeddings ({EXPECTED_RAW_DIM}D)...", flush=True)
    t0 = time.time()
    X_raw = np.load(EMBEDDINGS_PATH).astype(np.float32)
    elapsed = time.time() - t0
    print(
        f"  Shape: {X_raw.shape}  dtype: {X_raw.dtype}  loaded in {elapsed:.1f}s",
        flush=True,
    )
    assert X_raw.shape[1] == EXPECTED_RAW_DIM, (
        f"Expected {EXPECTED_RAW_DIM}-dim DINOv3-Large embeddings, got {X_raw.shape[1]}"
    )
    assert PCA_DIM < EXPECTED_RAW_DIM, (
        f"PCA_DIM={PCA_DIM} must be < input dim={EXPECTED_RAW_DIM}"
    )

    # Step 2: StandardScaler (float64 internally for numerical stability, cast back after)
    print(f"\nStandardScaler (zero-center + unit variance)...", flush=True)
    t0 = time.time()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)  # returns float64
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s", flush=True)

    # Step 3: PCA -> 768D
    # svd_solver='full' is deterministic (no randomized approximation).
    # For n=391K and d=1024, 'full' is feasible (~25-40 min on 32 CPUs).
    print(f"\nPCA: {EXPECTED_RAW_DIM}D -> {PCA_DIM}D (svd_solver='full')...", flush=True)
    t0 = time.time()
    pca = PCA(n_components=PCA_DIM, svd_solver="full")
    X_pca = pca.fit_transform(X_scaled).astype(np.float32)
    elapsed = time.time() - t0
    explained_var = float(pca.explained_variance_ratio_.sum())
    print(
        f"  PCA done in {elapsed:.1f}s  "
        f"explained variance: {explained_var * 100:.2f}%  "
        f"({PCA_DIM}/{EXPECTED_RAW_DIM} components)",
        flush=True,
    )
    print(f"  Output shape: {X_pca.shape}  dtype: {X_pca.dtype}", flush=True)

    # Step 4: L2-normalize
    print(f"\nL2-normalizing PCA embeddings...", flush=True)
    t0 = time.time()
    norms = np.linalg.norm(X_pca, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_pca = X_pca / norms
    elapsed = time.time() - t0
    norm_check = np.linalg.norm(X_pca, axis=1)
    print(
        f"  Done in {elapsed:.1f}s  "
        f"norm stats: mean={norm_check.mean():.6f}  "
        f"min={norm_check.min():.6f}  max={norm_check.max():.6f}",
        flush=True,
    )

    del X_raw, X_scaled  # free memory before seeds loop
    return X_pca, explained_var


# ============================================================================
# PIPELINE: OVERCLUSTERING + UPGMA  (identical to dinov3_large_oc_upgma_evaluation_v1.py)
# ============================================================================

def run_mbkmeans(X, K_micro, seed):
    """MiniBatch K-Means overclustering."""
    print(f"\n  [K-Means] K_micro={K_micro}, seed={seed}", flush=True)
    t0 = time.time()

    kmeans = MiniBatchKMeans(
        n_clusters=K_micro,
        init="k-means++",
        n_init=3,
        batch_size=MBKM_BATCH_SIZE,
        max_iter=MBKM_MAX_ITER,
        random_state=seed,
        verbose=0,
    )
    cluster_assignments = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_.astype(np.float32)

    # L2-normalize centroids before cosine distance
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    centroids = centroids / norms

    sizes = np.bincount(cluster_assignments, minlength=K_micro)
    n_empty = int((sizes == 0).sum())
    elapsed = time.time() - t0
    print(
        f"  [K-Means] Done in {elapsed:.1f}s  "
        f"empty_clusters={n_empty}  "
        f"median_size={int(np.median(sizes[sizes > 0]))}",
        flush=True,
    )
    return centroids, cluster_assignments


def build_upgma(centroids):
    """UPGMA linkage on L2-normalized centroids using cosine distance."""
    print(
        f"  [UPGMA] Computing pairwise cosine distances ({len(centroids)} centroids)...",
        flush=True,
    )
    t0 = time.time()
    D_condensed = pdist(centroids, metric="cosine")
    t1 = time.time()
    print(f"  [UPGMA] pdist done in {t1 - t0:.1f}s, building linkage...", flush=True)
    Z = linkage(D_condensed, method="average")
    elapsed = time.time() - t0
    print(
        f"  [UPGMA] Linkage built in {elapsed:.1f}s  "
        f"height range: [{Z[:, 2].min():.6f}, {Z[:, 2].max():.6f}]",
        flush=True,
    )
    return Z


def cut_dendrogram_at_K(Z, K, cluster_assignments):
    """Cut dendrogram at K clusters and map back to image-level labels."""
    mc_labels = fcluster(Z, t=K, criterion="maxclust")
    image_labels = mc_labels[cluster_assignments]
    return image_labels


def compute_metrics_at_level(image_labels, gt_labels):
    """Compute NMI and ARI between predicted and ground truth labels."""
    nmi = float(normalized_mutual_info_score(gt_labels, image_labels,
                                              average_method="arithmetic"))
    ari = float(adjusted_rand_score(gt_labels, image_labels))
    return nmi, ari


# ============================================================================
# PER-SEED EVALUATION
# ============================================================================

def run_one_seed(seed, X, gt):
    """Run full OC-UPGMA pipeline for one seed with oracle K."""
    print(f"\n{'=' * 60}", flush=True)
    print(f"SEED {seed}", flush=True)
    print(f"  Embedding dim: {X.shape[1]}D (PCA-{PCA_DIM})", flush=True)
    print(f"  Oracle K: {ORACLE_K}", flush=True)

    t_seed = time.time()

    # Step 1: Overclustering
    centroids, cluster_assignments = run_mbkmeans(X, K_MICRO, seed)

    # Step 2: UPGMA dendrogram
    Z = build_upgma(centroids)

    # Step 3: Cut at oracle K and compute metrics
    print(f"\n  [Metrics] Cutting dendrogram and computing NMI/ARI...", flush=True)
    seed_results = {}

    for level in LEVELS:
        K = ORACLE_K[level]
        image_labels = cut_dendrogram_at_K(Z, K, cluster_assignments)
        nmi, ari = compute_metrics_at_level(image_labels, gt[level])
        seed_results[level] = {"K": K, "NMI": nmi, "ARI": ari}
        print(
            f"  {level:8s}: K={K:5d}  NMI={nmi:.4f}  ARI={ari:.4f}",
            flush=True,
        )

    elapsed = time.time() - t_seed
    print(f"\n  Seed {seed} completed in {elapsed:.1f}s ({elapsed / 60:.1f} min)", flush=True)

    return {
        "seed": seed,
        "oracle_K": ORACLE_K,
        "metrics": seed_results,
        "elapsed_seconds": round(elapsed, 1),
    }


# ============================================================================
# SUMMARY
# ============================================================================

def compute_summary(all_results):
    """Compute mean and std across seeds for each level."""
    summary = {}
    for level in LEVELS:
        nmis = [r["metrics"][level]["NMI"] for r in all_results]
        aris = [r["metrics"][level]["ARI"] for r in all_results]
        n = len(nmis)
        nmi_mean = sum(nmis) / n
        ari_mean = sum(aris) / n
        nmi_std = (sum((x - nmi_mean) ** 2 for x in nmis) / n) ** 0.5
        ari_std = (sum((x - ari_mean) ** 2 for x in aris) / n) ** 0.5
        summary[level] = {
            "NMI_mean": round(nmi_mean, 6),
            "NMI_std": round(nmi_std, 6),
            "ARI_mean": round(ari_mean, 6),
            "ARI_std": round(ari_std, 6),
        }
    return summary


# ============================================================================
# MAIN
# ============================================================================

def main():
    t_global = time.time()
    print("=" * 60, flush=True)
    print("DINOv3-Large PCA-768 OC-UPGMA Evaluation v1", flush=True)
    print(f"Date:        {datetime.now().isoformat()}", flush=True)
    print(f"Embedding:   {EMBEDDINGS_PATH}", flush=True)
    print(f"PCA dim:     {EXPECTED_RAW_DIM}D -> {PCA_DIM}D", flush=True)
    print(f"K_micro:     {K_MICRO}", flush=True)
    print(f"Seeds:       {SEEDS}", flush=True)
    print(f"Oracle K:    {ORACLE_K}", flush=True)
    print("=" * 60, flush=True)
    print(
        "PURPOSE: Dimensionality-matched comparison with BioCLIP-2 (768D).\n"
        "         Same SSL DINOv3-Large model; only dimensionality differs.\n"
        "         If DINOv3-Large PCA-768 > BioCLIP-2 768D: SSL quality > supervised CLIP.",
        flush=True,
    )
    print("=" * 60, flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load taxonomy and ground truth
    taxonomy = load_taxonomy()
    gt, label_maps, species_from_path = load_ground_truth(taxonomy)

    # Load embeddings and project to 768D (done once, outside seeds loop)
    X, explained_var = load_and_project_embeddings()

    N = X.shape[0]
    assert len(species_from_path) == N, (
        f"Image count mismatch: {len(species_from_path)} paths vs {N} embeddings"
    )
    assert X.shape[1] == PCA_DIM, (
        f"PCA output dim mismatch: expected {PCA_DIM}, got {X.shape[1]}"
    )

    t_pca_done = time.time()
    print(
        f"\nPre-processing complete in {(t_pca_done - t_global) / 60:.1f} min. "
        f"Starting seeds loop...",
        flush=True,
    )

    # Run all seeds
    all_results = []
    for i, seed in enumerate(SEEDS, 1):
        print(f"\n[{i}/{len(SEEDS)}] Starting seed {seed}...", flush=True)
        result = run_one_seed(seed, X, gt)
        all_results.append(result)

        # Checkpoint after every seed (not every N seeds) - ensures no work is lost
        checkpoint = {
            "experiment": "DINOv3-Large PCA-768 OC-UPGMA Evaluation v1",
            "status": "partial" if i < len(SEEDS) else "complete",
            "checkpoint_time": datetime.now().isoformat(),
            "seeds_completed": i,
            "seeds_total": len(SEEDS),
            "pca_dim": PCA_DIM,
            "pca_explained_variance_ratio": round(explained_var, 6),
            "per_seed_results": all_results,
        }
        with open(CHECKPOINT_JSON, "w") as f:
            json.dump(checkpoint, f, indent=2)
        print(
            f"  [Checkpoint] Saved {i}/{len(SEEDS)} seeds -> {CHECKPOINT_JSON}",
            flush=True,
        )

    # Summary statistics across seeds
    summary = compute_summary(all_results)

    print("\n" + "=" * 60, flush=True)
    print("SUMMARY (DINOv3-Large PCA-768, OC-UPGMA, oracle K)", flush=True)
    print("=" * 60, flush=True)
    for level in LEVELS:
        s = summary[level]
        print(
            f"  {level:8s}: NMI={s['NMI_mean']:.4f}+/-{s['NMI_std']:.4f}  "
            f"ARI={s['ARI_mean']:.4f}+/-{s['ARI_std']:.4f}",
            flush=True,
        )

    # Save final JSON
    total_s = round(time.time() - t_global, 1)
    output = {
        "experiment": "DINOv3-Large PCA-768 OC-UPGMA Evaluation v1",
        "description": (
            "Dimensionality-matched comparison: DINOv3-Large (ViT-L/14, 304M, SSL) "
            "projected from 1024D to 768D via PCA, vs BioCLIP-2 (ViT-L/14, 304M, CLIP, "
            "768D native). Identical OC-UPGMA pipeline. Isolates whether the SSL advantage "
            "of DINOv3-Large over BioCLIP-2 persists when both embeddings are 768D."
        ),
        "embedding_raw": (
            "dinov3_large_ssl_v2.3_512px/cls_embeddings.npy "
            f"(391,374 x {EXPECTED_RAW_DIM}, float32)"
        ),
        "embedding_pca": f"PCA-{PCA_DIM} of above (StandardScaler -> PCA -> L2-normalize)",
        "pca_explained_variance_ratio": round(explained_var, 6),
        "model": "facebook/dinov3-large-pretrain-lvd1689m (ViT-L/14, 304M params, SSL)",
        "K_micro": K_MICRO,
        "oracle_K": ORACLE_K,
        "seeds": SEEDS,
        "per_seed_results": all_results,
        "summary": summary,
        "total_runtime_s": total_s,
        "completed": datetime.now().isoformat(),
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {OUTPUT_JSON}", flush=True)

    print(f"\n{'=' * 60}", flush=True)
    print(
        f"DINOv3-Large PCA-768 OC-UPGMA Evaluation v1 -- DONE in "
        f"{total_s / 60:.1f} min",
        flush=True,
    )
    print(f"{'=' * 60}", flush=True)


if __name__ == "__main__":
    main()
