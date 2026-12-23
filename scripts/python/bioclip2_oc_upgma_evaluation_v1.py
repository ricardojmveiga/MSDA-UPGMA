#!/usr/bin/env python3
"""
BioCLIP-2 OC-UPGMA Evaluation v1
==================================

Runs the SAME overclustering-UPGMA pipeline on BioCLIP-2 768D embeddings
(oracle K) to create a FAIR comparison with DINOv3-7B 4096D embeddings.

This isolates the EMBEDDING QUALITY difference:
  - OC-UPGMA on DINOv3-7B (4096D) -> NMI ~0.716 (from job <JOB>)
  - OC-UPGMA on BioCLIP-2  (768D)  -> NMI = ?  (this script)

Pipeline per seed (identical to msda_end_to_end_evaluation_v1.py):
  1. MiniBatch K-Means (K_micro=5000) on BioCLIP-2 embeddings
  2. L2-normalize centroids
  3. Pairwise cosine distance on centroids
  4. UPGMA linkage (method='average')
  5. Cut dendrogram at oracle K per level
  6. Compute NMI/ARI at all 4 taxonomic levels
  7. Save summary JSON

Seeds: 42, 123, 456, 789, 2024 (same as DINOv3-7B evaluation)

Oracle K (Betancur-R 2017 / Family_Updated):
  Order=68, Family=252, Genus=982, Species=2540

BioCLIP-2 embeddings: bioclip2_embeddings_dinov3_order.npy
  - 391,374 x 768, float32, aligned to DINOv3 paths.json order
  - Model: imageomics/bioclip-2 (ViT-L/14, 768-dim)

Output: bioclip2_results/bioclip2_oc_upgma_evaluation_v1.json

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
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings")

# BioCLIP-2 embeddings (768D, aligned to DINOv3 paths.json order)
EMBEDDINGS_PATH = BASE / "bioclip2" / "bioclip2_embeddings_dinov3_order.npy"
# Use DINOv3-7B paths.json for species extraction (BioCLIP2 aligned to same order)
PATHS_JSON = BASE / "dinov3_7b_ssl_v2.3_512px" / "paths.json"
TAXONOMY_CSV = BASE / "metadata" / "species_order_mapping_dual_taxonomy.csv"

OUTPUT_DIR = BASE / "bioclip2_results"
OUTPUT_JSON = OUTPUT_DIR / "bioclip2_oc_upgma_evaluation_v1.json"
CHECKPOINT_INTERVAL = 3
CHECKPOINT_JSON = OUTPUT_DIR / "bioclip2_oc_upgma_evaluation_v1_checkpoint.json"

# Overclustering resolution - IDENTICAL to DINOv3 evaluation
K_MICRO = 5000
MBKM_BATCH_SIZE = 10000
MBKM_MAX_ITER = 300

# Oracle K values (dual-taxonomy)
ORACLE_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}

# Seeds - IDENTICAL to DINOv3 evaluation
SEEDS = [42, 123, 456, 789, 2024]

# Taxonomic levels in coarse-to-fine order
LEVELS = ["order", "family", "genus", "species"]

# Taxonomy CSV columns
COL_SPECIES = "Species"
COL_GENUS = "Genus"
COL_FAMILY = "Family_Updated"
COL_ORDER = "Order_BetancurR2017"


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
    Returns: gt (dict), label_maps (dict), species_from_path (list)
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


def load_embeddings():
    """Load BioCLIP-2 embeddings (391,374 x 768, float32)."""
    print("\nLoading BioCLIP-2 embeddings...", flush=True)
    t0 = time.time()
    X = np.load(EMBEDDINGS_PATH).astype(np.float32)
    elapsed = time.time() - t0
    print(f"  Shape: {X.shape}  dtype: {X.dtype}  loaded in {elapsed:.1f}s", flush=True)
    assert X.shape[1] == 768, f"Expected 768-dim BioCLIP-2 embeddings, got {X.shape[1]}"
    return X


# ============================================================================
# PIPELINE: OVERCLUSTERING + UPGMA
# ============================================================================

def run_mbkmeans(X, K_micro, seed):
    """MiniBatch K-Means overclustering (identical to DINOv3 evaluation)."""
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

    # L2-normalize centroids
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
    """UPGMA linkage on L2-normalized centroids (identical to DINOv3 evaluation)."""
    print(f"  [UPGMA] Computing pairwise cosine distances ({len(centroids)} centroids)...",
          flush=True)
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

def run_one_seed(seed, X, gt, taxonomy):
    """Run full OC-UPGMA pipeline for one seed with oracle K."""
    print(f"\n{'=' * 60}", flush=True)
    print(f"SEED {seed}", flush=True)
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
    print("BioCLIP-2 OC-UPGMA Evaluation v1", flush=True)
    print(f"Date:      {datetime.now().isoformat()}", flush=True)
    print(f"Embedding: {EMBEDDINGS_PATH}", flush=True)
    print(f"K_micro:   {K_MICRO}", flush=True)
    print(f"Seeds:     {SEEDS}", flush=True)
    print(f"Oracle K:  {ORACLE_K}", flush=True)
    print("=" * 60, flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    taxonomy = load_taxonomy()
    gt, label_maps, species_from_path = load_ground_truth(taxonomy)
    X = load_embeddings()

    N = X.shape[0]
    assert len(species_from_path) == N, f"Image count mismatch: {len(species_from_path)} vs {N}"

    # Run all seeds
    all_results = []
    for i, seed in enumerate(SEEDS, 1):
        print(f"\n[{i}/{len(SEEDS)}] Starting seed {seed}...", flush=True)
        result = run_one_seed(seed, X, gt, taxonomy)
        all_results.append(result)

        # Checkpoint
        if i % CHECKPOINT_INTERVAL == 0:
            checkpoint = {
                "experiment": "BioCLIP-2 OC-UPGMA Evaluation v1",
                "status": "partial",
                "checkpoint_time": datetime.now().isoformat(),
                "seeds_completed": i,
                "per_seed_results": all_results,
            }
            with open(CHECKPOINT_JSON, "w") as f:
                json.dump(checkpoint, f, indent=2)
            print(f"  [Checkpoint] Saved {i} seeds to {CHECKPOINT_JSON}", flush=True)

    # Summary
    summary = compute_summary(all_results)

    print("\n" + "=" * 60, flush=True)
    print("SUMMARY (BioCLIP-2, OC-UPGMA, oracle K)", flush=True)
    print("=" * 60, flush=True)
    for level in LEVELS:
        s = summary[level]
        print(
            f"  {level:8s}: NMI={s['NMI_mean']:.4f}+/-{s['NMI_std']:.4f}  "
            f"ARI={s['ARI_mean']:.4f}+/-{s['ARI_std']:.4f}",
            flush=True,
        )

    # Save final JSON
    output = {
        "experiment": "BioCLIP-2 OC-UPGMA Evaluation v1",
        "description": "Same OC-UPGMA pipeline as DINOv3-7B but on BioCLIP-2 768D embeddings. "
                       "Isolates embedding quality difference for fair comparison.",
        "embedding": "bioclip2_embeddings_dinov3_order.npy (391,374 x 768, float32)",
        "model": "imageomics/bioclip-2 (ViT-L/14, supervised with taxonomic text)",
        "K_micro": K_MICRO,
        "oracle_K": ORACLE_K,
        "seeds": SEEDS,
        "per_seed_results": all_results,
        "summary": summary,
        "total_runtime_s": round(time.time() - t_global, 1),
        "completed": datetime.now().isoformat(),
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {OUTPUT_JSON}", flush=True)

    total_min = (time.time() - t_global) / 60
    print(f"\n{'=' * 60}", flush=True)
    print(f"BioCLIP-2 OC-UPGMA Evaluation v1 -- DONE in {total_min:.1f} min", flush=True)
    print(f"{'=' * 60}", flush=True)


if __name__ == "__main__":
    main()
