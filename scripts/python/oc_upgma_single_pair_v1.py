#!/usr/bin/env python3
"""
oc_upgma_single_pair_v1.py - Run ONE (backbone, seed) OC-UPGMA evaluation.

Designed for SLURM job arrays: each array task runs one (backbone, seed) pair.
Pipeline is IDENTICAL to oc_upgma_10seed_extension_v1.py but accepts
BACKBONE_IDX and SEED as command-line arguments.

Usage:
    python3 -u oc_upgma_single_pair_v1.py <backbone_idx> <seed>

    backbone_idx: 0 = DINOv3-7B, 1 = BioCLIP-2
    seed: integer (e.g., 100, 200, 300, 400, 500)

Output:
    10seed_extension/oc_upgma_pair_<backbone>_seed<seed>.json
"""

import sys
import json
import time
import numpy as np
from pathlib import Path

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import normalize
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

# ============================================================================
# CONFIGURATION - IDENTICAL to oc_upgma_10seed_extension_v1.py
# ============================================================================

BASE = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings")

PATHS_JSON = BASE / "dinov3_7b_ssl_v2.3_512px" / "paths.json"
TAXONOMY_CSV = BASE / "metadata" / "species_order_mapping_dual_taxonomy.csv"
OUTPUT_DIR = BASE / "10seed_extension"

K_MICRO = 5000
MBKM_BATCH_SIZE = 10000
MBKM_MAX_ITER = 300
MBKM_N_INIT = 3

ORACLE_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}
LEVELS = ["order", "family", "genus", "species"]

COL_SPECIES = "Species"
COL_GENUS = "Genus"
COL_FAMILY = "Family_Updated"
COL_ORDER = "Order_BetancurR2017"

BACKBONES = [
    {
        "name": "dinov3_7b",
        "label": "DINOv3-7B (4096-dim CLS, 512px)",
        "embeddings_path": BASE / "dinov3_7b_ssl_v2.3_512px" / "cls_embeddings.npy",
        "expected_dim": 4096,
    },
    {
        "name": "bioclip2",
        "label": "BioCLIP-2 (768-dim ViT-L/14)",
        "embeddings_path": BASE / "bioclip2" / "bioclip2_embeddings_dinov3_order.npy",
        "expected_dim": 768,
    },
]


def load_ground_truth():
    """Load paths.json and taxonomy CSV, build per-level label arrays."""
    import pandas as pd

    print("Loading ground truth...", flush=True)
    with open(PATHS_JSON) as f:
        paths = json.load(f)

    species_list = [Path(p).parent.name for p in paths]
    tax_df = pd.read_csv(TAXONOMY_CSV)

    species_to_labels = {}
    for level, col in zip(LEVELS, [COL_ORDER, COL_FAMILY, COL_GENUS, COL_SPECIES]):
        mapping = dict(zip(tax_df[COL_SPECIES], tax_df[col]))
        labels = [mapping.get(sp, "UNKNOWN") for sp in species_list]
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        species_to_labels[level] = le.fit_transform(labels)

    print(f"  Ground truth: {len(species_list)} images, {len(LEVELS)} levels", flush=True)
    return species_to_labels


def load_embeddings(backbone):
    """Load and validate embeddings."""
    emb_path = backbone["embeddings_path"]
    expected_dim = backbone["expected_dim"]

    print(f"  Loading embeddings: {emb_path}", flush=True)
    emb = np.load(emb_path).astype(np.float32)
    assert emb.ndim == 2, f"Expected 2D, got {emb.ndim}D"
    assert emb.shape[1] == expected_dim, f"Expected dim={expected_dim}, got {emb.shape[1]}"
    print(f"  Shape: {emb.shape}, dtype: {emb.dtype}", flush=True)
    return emb


def run_oc_upgma(emb, seed, gt_labels):
    """Run OC-UPGMA pipeline: MiniBatch K-Means → L2-norm centroids → UPGMA → cut."""
    t0 = time.time()

    # Step 1: Overclustering
    print(f"    MiniBatch K-Means (K={K_MICRO}, seed={seed})...", flush=True)
    mbkm = MiniBatchKMeans(
        n_clusters=K_MICRO,
        batch_size=MBKM_BATCH_SIZE,
        max_iter=MBKM_MAX_ITER,
        n_init=MBKM_N_INIT,
        random_state=seed,
        verbose=0,
    )
    micro_labels = mbkm.fit_predict(emb)
    centroids = mbkm.cluster_centers_
    t_km = time.time() - t0
    print(f"    K-Means done in {t_km:.1f}s", flush=True)

    # Step 2: L2-normalize centroids
    centroids = normalize(centroids, norm="l2")

    # Step 3: UPGMA linkage on cosine distance
    print(f"    UPGMA linkage ({K_MICRO} centroids)...", flush=True)
    t1 = time.time()
    dists = pdist(centroids, metric="cosine")
    Z = linkage(dists, method="average")
    t_link = time.time() - t1
    print(f"    Linkage done in {t_link:.1f}s", flush=True)

    # Step 4: Cut dendrogram at each oracle K
    results = {}
    for level in LEVELS:
        K = ORACLE_K[level]
        micro_to_cluster = fcluster(Z, t=K, criterion="maxclust")
        pred = micro_to_cluster[micro_labels] - 1  # 0-indexed
        gt = gt_labels[level]

        nmi = normalized_mutual_info_score(gt, pred, average_method="arithmetic")
        ari = adjusted_rand_score(gt, pred)

        results[level] = {"K": K, "NMI": round(nmi, 6), "ARI": round(ari, 6)}
        print(f"    {level}: NMI={nmi:.4f}, ARI={ari:.4f}", flush=True)

    total_time = time.time() - t0
    results["_runtime_seconds"] = round(total_time, 1)
    return results


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <backbone_idx> <seed>")
        print(f"  backbone_idx: 0=DINOv3-7B, 1=BioCLIP-2")
        sys.exit(1)

    backbone_idx = int(sys.argv[1])
    seed = int(sys.argv[2])

    assert 0 <= backbone_idx < len(BACKBONES), f"Invalid backbone_idx: {backbone_idx}"
    backbone = BACKBONES[backbone_idx]
    bname = backbone["name"]

    print("=" * 60, flush=True)
    print(f"OC-UPGMA Single Pair: {bname}, seed={seed}", flush=True)
    print("=" * 60, flush=True)

    # Load ground truth
    gt_labels = load_ground_truth()

    # Load embeddings
    emb = load_embeddings(backbone)

    # Run pipeline
    print(f"\n  Running OC-UPGMA (seed={seed})...", flush=True)
    results = run_oc_upgma(emb, seed, gt_labels)

    # Save output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"oc_upgma_pair_{bname}_seed{seed}.json"
    output = {
        "backbone": bname,
        "backbone_label": backbone["label"],
        "seed": seed,
        "K_micro": K_MICRO,
        "oracle_K": ORACLE_K,
        "levels": results,
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
