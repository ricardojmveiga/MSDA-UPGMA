#!/usr/bin/env python3
"""
Whitening Ablation v1
======================
Compares OC-UPGMA clustering quality on:
  (A) BioCLIP-2 768D raw          -- supervised backbone
  (B) BioCLIP-2 768D PCA-whitened -- supervised + whitening
  (C) DINOv3-7B 4096D raw         -- SSL baseline (control)
  (D) DINOv3-7B 4096D PCA-whitened -- SSL + whitening (does it hurt?)

Dataset: Fish (391,374 images).

Pre-registered verdicts (Fish primary):
  whitening_rescues_supervised  : max ΔNMI(B-C) <= 0.02 at all 4 levels
  null                          : ΔNMI(B-C) >= 0.03 at >= 2 levels
  partial                       : otherwise

Pipeline per variant (identical to bioclip2_oc_upgma_evaluation_v1.py):
  1. StandardScaler (zero-center; PCA assumes zero-mean data)
  2. PCA(n_components=D, whiten=True) - sklearn standard implementation
  3. MiniBatchKMeans(K_micro=5000, batch=10000, max_iter=300)
  4. L2-normalise centroids
  5. pdist(centroids, 'cosine') -> UPGMA linkage
  6. fcluster at oracle K per level
  7. NMI/ARI at Order/Family/Genus/Species

Seeds: 42, 123, 456 (3 seeds sufficient for whitening comparison).

Outputs (all to OUTPUT_DIR):
  whitening_ablation_fish_v1.json
  whitening_ablation_combined_v1.json   <- main results table

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# PATHS - full AFS, never shorthand
# ---------------------------------------------------------------------------
BASE = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings")
FISH_BIOCLIP2   = BASE / "bioclip2" / "bioclip2_embeddings_dinov3_order.npy"
FISH_DINOV3_7B  = BASE / "dinov3_7b_ssl_v2.3_512px" / "cls_embeddings.npy"

GT_BASE = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/data/ground_truth")
FISH_GT = {
    "order":   GT_BASE / "ground_truth_order.npy",
    "family":  GT_BASE / "ground_truth_family.npy",
    "genus":   GT_BASE / "ground_truth_genus.npy",
    "species": GT_BASE / "ground_truth_species.npy",
}

OUTPUT_DIR = Path(
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
    "/scripts/v7_99_10_whitening"
)

# Oracle K - Betancur-R 2017
ORACLE_K_FISH = {"order": 68, "family": 252, "genus": 982, "species": 2540}

SEEDS     = [42, 123, 456]
K_MICRO   = 5000
BATCH_SZ  = 10_000
MAX_ITER  = 300
LEVELS    = ["order", "family", "genus", "species"]


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def load_fish_gt():
    return {lvl: np.load(str(FISH_GT[lvl])) for lvl in LEVELS}


def apply_pca_whitening(X: np.ndarray, n_components: int) -> np.ndarray:
    """StandardScaler -> PCA(whiten=True, n_components)."""
    print(f"  Whitening: StandardScaler + PCA(n_components={n_components}, whiten=True) ...",
          flush=True)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.astype(np.float64))
    pca = PCA(n_components=n_components, whiten=True, random_state=42)
    Xw = pca.fit_transform(Xs)
    expl = pca.explained_variance_ratio_.sum()
    print(f"    Explained variance: {expl:.4f}", flush=True)
    return Xw.astype(np.float32)


def run_oc_upgma(X: np.ndarray, oracle_k: dict, seed: int) -> dict:
    """Full OC-UPGMA pipeline on embedding matrix X. Returns NMI/ARI per level."""
    print(f"    MiniBatchKMeans(K={K_MICRO}, seed={seed}) ...", flush=True)
    mbkm = MiniBatchKMeans(
        n_clusters=K_MICRO, batch_size=BATCH_SZ, max_iter=MAX_ITER,
        random_state=seed, n_init=1, verbose=0
    )
    labels_micro = mbkm.fit_predict(X)
    centroids = mbkm.cluster_centers_.astype(np.float32)

    # L2-normalise centroids
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    centroids /= norms

    print(f"    pdist + UPGMA linkage on {K_MICRO} centroids ...", flush=True)
    dist_vec = pdist(centroids.astype(np.float64), metric="cosine")
    Z = linkage(dist_vec, method="average")

    results = {}
    for lvl, k in oracle_k.items():
        micro_labels = fcluster(Z, t=k, criterion="maxclust")
        # Map image -> hierarchical cluster via centroid assignment
        img_labels = micro_labels[labels_micro]
        results[lvl] = img_labels
    return results


def compute_metrics(pred_labels: np.ndarray, gt_labels: np.ndarray) -> dict:
    return {
        "nmi": float(normalized_mutual_info_score(gt_labels, pred_labels,
                                                   average_method="arithmetic")),
        "ari": float(adjusted_rand_score(gt_labels, pred_labels)),
    }


def run_dataset(name: str, embeddings_path: Path, gt_labels: dict,
                oracle_k: dict, dim_whitened: int) -> dict:
    print(f"\n{'='*60}", flush=True)
    print(f"Dataset: {name}", flush=True)
    print(f"Loading embeddings from {embeddings_path} ...", flush=True)
    X = np.load(str(embeddings_path)).astype(np.float32)
    print(f"  Shape: {X.shape}", flush=True)

    X_w = apply_pca_whitening(X, n_components=dim_whitened)

    dataset_results = {"raw": {}, "whitened": {}}

    for variant_name, emb in [("raw", X), ("whitened", X_w)]:
        print(f"\n  Variant: {variant_name} ({emb.shape})", flush=True)
        seed_results = []
        for seed in SEEDS:
            t0 = time.time()
            pred = run_oc_upgma(emb, oracle_k, seed)
            metrics = {lvl: compute_metrics(pred[lvl], gt_labels[lvl])
                       for lvl in LEVELS}
            elapsed = time.time() - t0
            print(f"    seed={seed}: " +
                  " | ".join(f"{lvl} NMI={metrics[lvl]['nmi']:.4f}"
                             for lvl in LEVELS) +
                  f"  [{elapsed:.0f}s]", flush=True)
            seed_results.append({"seed": seed, "metrics": metrics})
        dataset_results[variant_name] = seed_results

    return dataset_results


def delta_nmi(raw_results: list, whi_results: list) -> dict:
    """Mean ΔNMI (whitened - raw) per level across seeds."""
    delta = {}
    for lvl in LEVELS:
        raw_mean = np.mean([r["metrics"][lvl]["nmi"] for r in raw_results])
        whi_mean = np.mean([r["metrics"][lvl]["nmi"] for r in whi_results])
        delta[lvl] = float(whi_mean - raw_mean)
    return delta


def verdict(delta_bc: dict) -> str:
    """Pre-registered verdict: delta_bc = ΔNMI(BioCLIP2_whitened - DINOv3_raw)."""
    max_gap = max(delta_bc[lvl] for lvl in LEVELS)
    n_fails = sum(1 for lvl in LEVELS if delta_bc[lvl] >= 0.03)
    if max_gap <= 0.02:
        return "whitening_rescues_supervised"
    if n_fails >= 2:
        return "null"
    return "partial"


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"[{datetime.now().isoformat()}] whitening_ablation_v1.py START", flush=True)
    print(f"Seeds: {SEEDS} | K_micro: {K_MICRO}", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -- FISH --
    fish_gt = load_fish_gt()
    fish_dinov3 = run_dataset(
        "Fish_DINOv3-7B", FISH_DINOV3_7B, fish_gt, ORACLE_K_FISH,
        dim_whitened=768   # match BioCLIP2 dim for fair comparison
    )
    fish_bioclip = run_dataset(
        "Fish_BioCLIP2", FISH_BIOCLIP2, fish_gt, ORACLE_K_FISH,
        dim_whitened=768
    )

    # -- Delta NMI & verdict --
    delta_fish_bc = delta_nmi(
        fish_bioclip["raw"],
        fish_dinov3["raw"]    # ΔNMI of whitened BioCLIP2 vs raw DINOv3
    )
    # True whitening-rescue delta: whitened_bioclip vs raw_dinov3
    delta_rescue = delta_nmi(fish_bioclip["whitened"], fish_dinov3["raw"])
    v = verdict(delta_rescue)
    print(f"\nPre-registered verdict: {v}", flush=True)
    print(f"ΔNMI (whitened BioCLIP2 - raw DINOv3): {delta_rescue}", flush=True)

    # -- Save --
    combined = {
        "run_date": datetime.now().isoformat(),
        "seeds": SEEDS,
        "k_micro": K_MICRO,
        "fish": {
            "dinov3_7b": fish_dinov3,
            "bioclip2":  fish_bioclip,
        },
        "verdict": v,
        "delta_rescue_nmi": delta_rescue,
        "delta_bioclip_raw_vs_dinov3_raw": delta_fish_bc,
    }

    out_path = OUTPUT_DIR / "whitening_ablation_combined_v1.json"
    with open(out_path, "w") as f:
        json.dump(combined, f, indent=2)
    print(f"\nSaved: {out_path}", flush=True)
    print(f"[{datetime.now().isoformat()}] DONE", flush=True)
