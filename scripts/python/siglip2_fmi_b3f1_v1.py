#!/usr/bin/env python3
"""
SigLIP-2 SO400M - FMI and B3-F1 (B-Cubed) at Oracle K
=======================================================

Computes two metrics for the backbone comparison table:
  - FMI  (Fowlkes-Mallows Index, sklearn)
  - B3-F1 (B-Cubed precision/recall/F1, implemented directly)

For all 4 taxonomic levels (order, family, genus, species) and 5 seeds,
using the same MiniBatchKMeans configuration as siglip2_kmeans_oracle_v1.py.
Also recomputes NMI and ARI so every metric is co-located in one JSON.

B-Cubed F1 (per-sample definition):
  For sample i:
    precision_i = |{j in cluster(i) : class(j) == class(i)}| / |cluster(i)|
    recall_i    = |{j in class(i)   : cluster(j) == cluster(i)}| / |class(i)|
  B3_P  = mean(precision_i)
  B3_R  = mean(recall_i)
  B3_F1 = 2 * B3_P * B3_R / (B3_P + B3_R)

Configuration:
  - Embeddings:  siglip2_so400m/cls_embeddings.npy  (391,374 × 1152, float32, L2-norm)
  - Paths:       siglip2_so400m/paths.json
  - Taxonomy:    metadata/species_order_mapping_dual_taxonomy.csv
  - Oracle K:    order=68, family=252, genus=982, species=2540
  - Seeds:       [42, 123, 456, 789, 2024]
  - KMeans:      MiniBatchKMeans(batch_size=10000, max_iter=300, n_init=3)

Checkpointing:
  - After each seed, results are saved to siglip2_results/siglip2_fmi_b3f1_v1_checkpoint.json
  - Already-completed seeds are skipped on restart

Output:
  - siglip2_results/siglip2_fmi_b3f1_v1.json

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import csv
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings")

EMBEDDINGS_PATH = BASE / "siglip2_so400m" / "cls_embeddings.npy"
PATHS_JSON      = BASE / "siglip2_so400m" / "paths.json"
TAXONOMY_CSV    = BASE / "metadata" / "species_order_mapping_dual_taxonomy.csv"

OUTPUT_DIR  = BASE / "siglip2_results"
OUTPUT_JSON = OUTPUT_DIR / "siglip2_fmi_b3f1_v1.json"
CKPT_JSON   = OUTPUT_DIR / "siglip2_fmi_b3f1_v1_checkpoint.json"

# Oracle K - dual taxonomy (Betancur-R 2017 / Family_Updated)
ORACLE_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}

# Seeds - identical to siglip2_kmeans_oracle_v1
SEEDS = [42, 123, 456, 789, 2024]

# Taxonomic levels (coarse → fine)
LEVELS = ["order", "family", "genus", "species"]

# Taxonomy CSV column names
COL_SPECIES = "Species"
COL_GENUS   = "Genus"
COL_FAMILY  = "Family_Updated"
COL_ORDER   = "Order_BetancurR2017"

# MiniBatchKMeans hyperparameters - identical to siglip2_kmeans_oracle_v1
MBKM_BATCH_SIZE = 10000
MBKM_MAX_ITER   = 300
MBKM_N_INIT     = 3


# ============================================================================
# DATA LOADING
# ============================================================================

def load_embeddings() -> np.ndarray:
    """Load SigLIP-2 CLS embeddings and verify shape and L2 normalization."""
    print("\nLoading SigLIP-2 SO400M CLS embeddings...", flush=True)
    t0 = time.time()

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(f"Embeddings not found: {EMBEDDINGS_PATH}")

    X = np.load(str(EMBEDDINGS_PATH)).astype(np.float32)
    elapsed = time.time() - t0
    print(f"  Shape:  {X.shape}  dtype: {X.dtype}  loaded in {elapsed:.1f}s", flush=True)

    assert X.shape == (391374, 1152), \
        f"Unexpected embedding shape: {X.shape} (expected (391374, 1152))"

    norms = np.linalg.norm(X, axis=1)
    mean_norm = float(norms.mean())
    std_norm  = float(norms.std())
    print(f"  L2 norm: mean={mean_norm:.6f}  std={std_norm:.6f}", flush=True)
    assert abs(mean_norm - 1.0) < 0.01, \
        f"Embeddings are NOT L2-normalized (mean norm = {mean_norm:.6f})"

    n_zero = int((norms == 0).sum())
    assert n_zero == 0, f"Found {n_zero} zero-norm rows — corrupt embeddings!"
    print(f"  Zero-norm rows: {n_zero}  [OK]", flush=True)

    return X


def load_taxonomy() -> dict:
    """Load taxonomy CSV. Returns dict: species_name -> {genus, family, order}."""
    print("\nLoading taxonomy...", flush=True)
    taxonomy = {}
    with open(str(TAXONOMY_CSV)) as f:
        reader = csv.DictReader(f)
        for row in reader:
            taxonomy[row[COL_SPECIES]] = {
                "genus":  row[COL_GENUS],
                "family": row[COL_FAMILY],
                "order":  row[COL_ORDER],
            }
    n_genera   = len({v["genus"]  for v in taxonomy.values()})
    n_families = len({v["family"] for v in taxonomy.values()})
    n_orders   = len({v["order"]  for v in taxonomy.values()})
    print(
        f"  {len(taxonomy)} species, {n_genera} genera, "
        f"{n_families} families, {n_orders} orders (Betancur-R)",
        flush=True,
    )
    return taxonomy


def load_ground_truth(taxonomy: dict) -> dict:
    """
    Read paths.json, extract species from parent directory name, and encode
    integer ground-truth arrays for each taxonomic level.

    Image path format: .../images/{SpeciesName}/filename.jpg
    Species is Path(path).parent.name.

    Returns: gt_int - dict[level -> np.ndarray(N, dtype=int32)]
    """
    print("\nBuilding ground-truth labels from paths.json...", flush=True)
    t0 = time.time()

    with open(str(PATHS_JSON)) as f:
        raw = json.load(f)
    paths_list = raw if isinstance(raw, list) else raw["paths"]
    N = len(paths_list)
    print(f"  {N:,} images", flush=True)

    gt_raw = {level: [] for level in LEVELS}
    n_missing = 0

    for path in paths_list:
        species = Path(path).parent.name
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
        print(f"  WARNING: {n_missing} images have species not found in taxonomy CSV",
              flush=True)

    gt_int = {}
    for level in LEVELS:
        encoder = {}
        encoded = np.empty(N, dtype=np.int32)
        for i, name in enumerate(gt_raw[level]):
            if name not in encoder:
                encoder[name] = len(encoder)
            encoded[i] = encoder[name]
        gt_int[level] = encoded
        n_unique = len(encoder)
        print(f"  {level:10s}: {n_unique:4d} unique labels  (oracle K = {ORACLE_K[level]})",
              flush=True)

    elapsed = time.time() - t0
    print(f"  Ground truth built in {elapsed:.1f}s", flush=True)
    return gt_int


# ============================================================================
# B-CUBED F1
# ============================================================================

def b_cubed_f1(labels_true: np.ndarray, labels_pred: np.ndarray) -> tuple:
    """
    Compute B-Cubed precision, recall, and F1.

    Per-sample definition:
      precision_i = |cluster(i) intersect class(i)| / |cluster(i)|
      recall_i    = |class(i) intersect cluster(i)| / |class(i)|
      B3_F1 = 2 * mean(P_i) * mean(R_i) / (mean(P_i) + mean(R_i))

    Implementation uses numpy vectorized bincount for O(N) time.
    """
    N = len(labels_true)

    # Count class sizes: class_count[c] = number of samples with true label c
    n_classes   = int(labels_true.max()) + 1
    n_clusters  = int(labels_pred.max()) + 1
    class_count   = np.bincount(labels_true,  minlength=n_classes).astype(np.float32)
    cluster_count = np.bincount(labels_pred, minlength=n_clusters).astype(np.float32)

    # For each sample, count how many cluster-mates share its true label.
    # contingency[c, k] = number of samples with true label c and pred label k
    # We need this to compute per-sample precision and recall efficiently.
    #
    # For sample i with true label c and pred label k:
    #   numerator_i = contingency[c, k]   (shared in both)
    #   precision_i = contingency[c, k] / cluster_count[k]
    #   recall_i    = contingency[c, k] / class_count[c]

    # Build contingency via linear index
    linear_idx = labels_true.astype(np.int64) * n_clusters + labels_pred.astype(np.int64)
    contingency_flat = np.bincount(linear_idx, minlength=n_classes * n_clusters)
    contingency = contingency_flat.reshape(n_classes, n_clusters).astype(np.float32)

    # Per-sample numerator: contingency[true[i], pred[i]]
    numerator = contingency[labels_true, labels_pred]  # shape (N,)

    # Per-sample precision: numerator[i] / cluster_size[pred[i]]
    precision_per_sample = numerator / cluster_count[labels_pred]

    # Per-sample recall: numerator[i] / class_size[true[i]]
    recall_per_sample = numerator / class_count[labels_true]

    b3_p  = float(precision_per_sample.mean())
    b3_r  = float(recall_per_sample.mean())
    denom = b3_p + b3_r
    b3_f1 = float(2.0 * b3_p * b3_r / denom) if denom > 0.0 else 0.0

    return b3_p, b3_r, b3_f1


# ============================================================================
# CHECKPOINTING
# ============================================================================

def load_checkpoint() -> dict:
    """Load checkpoint JSON if it exists. Returns dict of already-completed seeds."""
    if CKPT_JSON.exists():
        with open(str(CKPT_JSON)) as f:
            ckpt = json.load(f)
        completed = [r["seed"] for r in ckpt.get("seed_results", [])]
        print(f"\nCheckpoint found: {CKPT_JSON}", flush=True)
        print(f"  Already completed seeds: {completed}", flush=True)
        return ckpt
    return {"seed_results": []}


def save_checkpoint(ckpt: dict) -> None:
    """Save checkpoint JSON after each completed seed."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(str(CKPT_JSON), "w") as f:
        json.dump(ckpt, f, indent=2)
    print(f"  Checkpoint saved: {CKPT_JSON}", flush=True)


# ============================================================================
# KMEANS + METRICS
# ============================================================================

def run_kmeans_one_level(X: np.ndarray, K: int, seed: int) -> tuple:
    """Run MiniBatchKMeans for one level and return predicted labels."""
    print(
        f"\n  [K-Means] K={K}  batch_size={MBKM_BATCH_SIZE}  "
        f"max_iter={MBKM_MAX_ITER}  n_init={MBKM_N_INIT}  seed={seed}",
        flush=True,
    )
    t0 = time.time()
    km = MiniBatchKMeans(
        n_clusters=K,
        batch_size=MBKM_BATCH_SIZE,
        max_iter=MBKM_MAX_ITER,
        n_init=MBKM_N_INIT,
        random_state=seed,
        verbose=0,
    )
    labels = km.fit_predict(X)
    elapsed = time.time() - t0

    n_unique = int(len(np.unique(labels)))
    print(
        f"  [K-Means] Done in {elapsed:.1f}s  "
        f"unique_clusters={n_unique}/{K}  inertia={km.inertia_:.2f}",
        flush=True,
    )
    if n_unique < K:
        print(f"  WARNING: {K - n_unique} empty clusters!", flush=True)

    return labels.astype(np.int32), float(km.inertia_), elapsed


def run_one_seed(seed: int, X: np.ndarray, gt_int: dict) -> dict:
    """Run MiniBatchKMeans at oracle K for all 4 levels, compute NMI/ARI/FMI/B3-F1."""
    print(f"\n{'=' * 65}", flush=True)
    print(f"SEED {seed}", flush=True)
    print(f"{'=' * 65}", flush=True)

    t_seed = time.time()
    seed_result = {"seed": seed, "levels": {}}

    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    for level in LEVELS:
        K = ORACLE_K[level]
        print(f"\n  --- {level.upper()}  (oracle K = {K}) ---", flush=True)

        labels, inertia, km_time = run_kmeans_one_level(X, K, seed)
        gt = gt_int[level]

        # NMI and ARI
        t_m = time.time()
        nmi = float(normalized_mutual_info_score(gt, labels, average_method="arithmetic"))
        ari = float(adjusted_rand_score(gt, labels))
        nmi_ari_time = time.time() - t_m
        print(
            f"  [NMI/ARI] NMI={nmi:.4f}  ARI={ari:.4f}  "
            f"(computed in {nmi_ari_time:.1f}s)",
            flush=True,
        )

        # FMI
        t_fmi = time.time()
        fmi = float(fowlkes_mallows_score(gt, labels))
        fmi_time = time.time() - t_fmi
        print(f"  [FMI]     FMI={fmi:.4f}  (computed in {fmi_time:.1f}s)", flush=True)

        # B3-F1
        t_b3 = time.time()
        b3_p, b3_r, b3_f1 = b_cubed_f1(gt, labels)
        b3_time = time.time() - t_b3
        print(
            f"  [B3-F1]   P={b3_p:.4f}  R={b3_r:.4f}  F1={b3_f1:.4f}  "
            f"(computed in {b3_time:.1f}s)",
            flush=True,
        )

        seed_result["levels"][level] = {
            "oracle_k":        K,
            "nmi":             nmi,
            "ari":             ari,
            "fmi":             fmi,
            "b3_precision":    round(b3_p,  6),
            "b3_recall":       round(b3_r,  6),
            "b3_f1":           round(b3_f1, 6),
            "inertia":         inertia,
            "unique_clusters": int(len(np.unique(labels))),
            "km_time_s":       round(km_time, 2),
        }

    elapsed_seed = time.time() - t_seed
    seed_result["total_time_s"] = round(elapsed_seed, 2)
    print(f"\n  Seed {seed} complete in {elapsed_seed:.1f}s", flush=True)
    return seed_result


# ============================================================================
# SUMMARY
# ============================================================================

def compute_summary(seed_results: list) -> dict:
    """Compute mean ± std over seeds for each level and every metric."""
    summary = {}
    for level in LEVELS:
        nmi_vals  = [r["levels"][level]["nmi"]    for r in seed_results]
        ari_vals  = [r["levels"][level]["ari"]    for r in seed_results]
        fmi_vals  = [r["levels"][level]["fmi"]    for r in seed_results]
        b3f1_vals = [r["levels"][level]["b3_f1"]  for r in seed_results]
        b3p_vals  = [r["levels"][level]["b3_precision"] for r in seed_results]
        b3r_vals  = [r["levels"][level]["b3_recall"]    for r in seed_results]
        summary[level] = {
            "nmi_mean":   round(float(np.mean(nmi_vals)),  4),
            "nmi_std":    round(float(np.std(nmi_vals)),   4),
            "ari_mean":   round(float(np.mean(ari_vals)),  4),
            "ari_std":    round(float(np.std(ari_vals)),   4),
            "fmi_mean":   round(float(np.mean(fmi_vals)),  4),
            "fmi_std":    round(float(np.std(fmi_vals)),   4),
            "b3f1_mean":  round(float(np.mean(b3f1_vals)), 4),
            "b3f1_std":   round(float(np.std(b3f1_vals)),  4),
            "b3p_mean":   round(float(np.mean(b3p_vals)),  4),
            "b3r_mean":   round(float(np.mean(b3r_vals)),  4),
        }
    return summary


def print_summary(summary: dict, seed_results: list) -> None:
    """Print per-seed and aggregate summary tables."""
    print(f"\n{'=' * 75}", flush=True)
    print("SUMMARY — SigLIP-2 SO400M  MiniBatchKMeans  Oracle K", flush=True)
    print(f"{'=' * 75}", flush=True)

    # Per-seed table
    print(f"\n{'Level':<10} {'Seed':>6}  {'NMI':>7}  {'ARI':>7}  {'FMI':>7}  {'B3-F1':>7}",
          flush=True)
    print("-" * 55, flush=True)
    for r in seed_results:
        seed = r["seed"]
        for level in LEVELS:
            lv = r["levels"][level]
            print(
                f"  {level:<8} {seed:>6}"
                f"  {lv['nmi']:>7.4f}  {lv['ari']:>7.4f}"
                f"  {lv['fmi']:>7.4f}  {lv['b3_f1']:>7.4f}",
                flush=True,
            )

    # Mean ± std table
    header = (
        f"\n{'Level':<10}  "
        f"{'NMI':>7} +/-{'':>1}  "
        f"{'ARI':>7} +/-{'':>1}  "
        f"{'FMI':>7} +/-{'':>1}  "
        f"{'B3-F1':>7} +/-{'':>1}"
    )
    print(header, flush=True)
    print("-" * 70, flush=True)
    for level in LEVELS:
        s = summary[level]
        print(
            f"  {level:<8}"
            f"  {s['nmi_mean']:>7.4f}+/-{s['nmi_std']:.4f}"
            f"  {s['ari_mean']:>7.4f}+/-{s['ari_std']:.4f}"
            f"  {s['fmi_mean']:>7.4f}+/-{s['fmi_std']:.4f}"
            f"  {s['b3f1_mean']:>7.4f}+/-{s['b3f1_std']:.4f}",
            flush=True,
        )
    print(f"{'=' * 75}", flush=True)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 75, flush=True)
    print("SigLIP-2 SO400M — FMI and B3-F1 at Oracle K", flush=True)
    print("Backbone Comparison Table", flush=True)
    print("=" * 75, flush=True)
    print(f"Timestamp:  {datetime.now().isoformat()}", flush=True)
    print(f"Embeddings: {EMBEDDINGS_PATH}", flush=True)
    print(f"Taxonomy:   {TAXONOMY_CSV}", flush=True)
    print(f"Oracle K:   {ORACLE_K}", flush=True)
    print(f"Seeds:      {SEEDS}", flush=True)
    print(f"KMeans:     batch_size={MBKM_BATCH_SIZE}  max_iter={MBKM_MAX_ITER}  "
          f"n_init={MBKM_N_INIT}", flush=True)
    print(f"Output:     {OUTPUT_JSON}", flush=True)

    # Load data
    X      = load_embeddings()
    tax    = load_taxonomy()
    gt_int = load_ground_truth(tax)

    # Load checkpoint (resume support)
    ckpt = load_checkpoint()
    completed_seeds = {r["seed"] for r in ckpt["seed_results"]}

    t_total = time.time()

    for seed in SEEDS:
        if seed in completed_seeds:
            print(f"\nSkipping seed {seed} (already in checkpoint).", flush=True)
            continue

        seed_result = run_one_seed(seed, X, gt_int)
        ckpt["seed_results"].append(seed_result)
        save_checkpoint(ckpt)

    seed_results = ckpt["seed_results"]
    total_elapsed = time.time() - t_total

    # Compute and print summary
    summary = compute_summary(seed_results)
    print_summary(summary, seed_results)

    # Build final output JSON
    output = {
        "experiment":       "SigLIP-2 SO400M — FMI and B3-F1 at Oracle K",
        "purpose":          "Backbone comparison — FMI and B3-F1 for Tab. S19",
        "backbone":         "google/siglip-2-so400m-patch16-512",
        "embedding_dim":    1152,
        "input_resolution": 512,
        "n_samples":        391374,
        "oracle_k":         ORACLE_K,
        "seeds":            SEEDS,
        "kmeans_config": {
            "batch_size": MBKM_BATCH_SIZE,
            "max_iter":   MBKM_MAX_ITER,
            "n_init":     MBKM_N_INIT,
        },
        "taxonomy_source":  "Betancur-R 2017 / Family_Updated dual taxonomy",
        "embeddings_path":  str(EMBEDDINGS_PATH),
        "metrics":          ["NMI (arithmetic)", "ARI", "FMI", "B3-F1"],
        "b3_definition":    (
            "Per-sample: P_i = |cluster(i) & class(i)| / |cluster(i)|, "
            "R_i = |class(i) & cluster(i)| / |class(i)|, "
            "B3-F1 = 2*mean(P_i)*mean(R_i) / (mean(P_i)+mean(R_i))"
        ),
        "timestamp":        datetime.now().isoformat(),
        "total_runtime_s":  round(total_elapsed, 2),
        "summary":          summary,
        "seed_results":     seed_results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(str(OUTPUT_JSON), "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nFinal results saved: {OUTPUT_JSON}", flush=True)
    print(f"Total runtime: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)", flush=True)
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
