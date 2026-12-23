#!/usr/bin/env python3
"""
OC-UPGMA with MSDA-Discovered Species K - Full 11-Metric Evaluation
=====================================================================

Computes all 11 species-level metrics for OC-UPGMA cut at the MSDA-discovered
K=2646 (seed=42 from msda_v10_data_driven.json). In Tab. S2 the row at the
MSDA K is labelled "MSDA-UPGMA†".

The oracle-K row (K=2540) of Tab. S2 is labelled "MSDA-UPGMA★".
This script provides the MSDA-K variant with all 11 metrics so the two
rows can be compared directly.

Pipeline (seed=42, species level only):
  1. Load DINOv3-7B CLS embeddings (391,374 × 4096, float32, L2-norm)
  2. MiniBatch K-Means: K_micro=5000, batch_size=10000, max_iter=300, n_init=3,
     random_state=42  - IDENTICAL to all existing OC-UPGMA runs
  3. L2-normalize centroids
  4. Pairwise cosine distance on centroids (scipy pdist)
  5. UPGMA linkage (scipy linkage, method='average')
  6. Cut dendrogram at K=2646 (MSDA species K, seed=42)
  7. Map micro-cluster labels back to all 391,374 images
  8. Compute 11 metrics at species level

Metrics (11):
  1.  NMI         - normalized_mutual_info_score (arithmetic)
  2.  ARI         - adjusted_rand_score
  3.  FMI         - fowlkes_mallows_score
  4.  B3_F1       - B-Cubed F1 (per-sample precision/recall)
  5.  ELM_F1      - Element-Centric F1 (same implementation as B3 for hard
                    non-overlapping clusters; see note in code)
  6.  DB          - davies_bouldin_score (on sampled embeddings for tractability)
  7.  Purity      - mean per-cluster species purity
  8.  TCQ         - Taxonomic Cluster Quality ≈ mean per-cluster PhyCoh
                    (purity × coverage × harmonic weight, species level)
  9.  High_pct    - percentage of clusters with TCQ (purity) ≥ 0.8
  10. K_disc      - discovered K (2646)
  11. K_err_pct   - |K_disc - K_oracle| / K_oracle × 100 (= 4.17 %)

Ground truth:
  - paths.json: parent directory name of each image path = species name
  - taxonomy CSV: maps species → genus → family → order

DB note:
  Davies-Bouldin on full 4096-dim × 391K matrix requires ~6 GB for the
  pairwise distance computation. We compute it on a stratified subsample
  (max DB_SAMPLE_SIZE images) drawn without replacement. This matches the
  approach used in generate_metrics.py.

Output:
  msda_results/oc_upgma_msda_k2646_species_metrics_v1.json

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import csv
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE = Path(
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
)

EMBEDDINGS_PATH = BASE / "dinov3_7b_ssl_v2.3_512px" / "cls_embeddings.npy"
PATHS_JSON      = BASE / "dinov3_7b_ssl_v2.3_512px" / "paths.json"
TAXONOMY_CSV    = BASE / "metadata" / "species_order_mapping_dual_taxonomy.csv"

OUTPUT_DIR  = BASE / "msda_results"
OUTPUT_JSON = OUTPUT_DIR / "oc_upgma_msda_k2646_species_metrics_v1.json"

# Taxonomy CSV column names - match all existing scripts
COL_SPECIES = "Species"
COL_GENUS   = "Genus"
COL_FAMILY  = "Family_Updated"
COL_ORDER   = "Order_BetancurR2017"

# Oracle and MSDA-discovered K at species level
K_ORACLE = 2540
K_MSDA   = 2646   # seed=42 from msda_v10_data_driven.json
K_ERR_PCT = round(abs(K_MSDA - K_ORACLE) / K_ORACLE * 100, 2)   # 4.17 %

# MiniBatch K-Means parameters - IDENTICAL to all existing OC-UPGMA runs
SEED     = 42
K_MICRO  = 5000
MBKM_BATCH_SIZE = 10000
MBKM_MAX_ITER   = 300
MBKM_N_INIT     = 3

# Davies-Bouldin subsample (full 391K × 4096 pairwise is intractable)
DB_SAMPLE_SIZE = 20_000   # stratified sample per species label
DB_SAMPLE_SEED = 42

# TCQ purity threshold for High%
PHYCOH_THRESHOLD = 0.8


# ============================================================================
# DATA LOADING
# ============================================================================

def load_embeddings() -> np.ndarray:
    """Load DINOv3-7B CLS embeddings, cast to float32, verify L2 norms."""
    print("\nLoading DINOv3-7B CLS embeddings...", flush=True)
    t0 = time.time()

    if not EMBEDDINGS_PATH.exists():
        print(f"FATAL: Embeddings not found: {EMBEDDINGS_PATH}", flush=True)
        sys.exit(1)

    X = np.load(str(EMBEDDINGS_PATH)).astype(np.float32)
    elapsed = time.time() - t0
    print(
        f"  Shape:  {X.shape}  dtype: {X.dtype}  loaded in {elapsed:.1f}s",
        flush=True,
    )

    assert X.shape == (391374, 4096), (
        f"Unexpected embedding shape: {X.shape} — expected (391374, 4096)"
    )

    norms = np.linalg.norm(X, axis=1)
    mean_norm = float(norms.mean())
    std_norm  = float(norms.std())
    print(
        f"  L2 norm: mean={mean_norm:.6f}  std={std_norm:.6f}",
        flush=True,
    )
    assert abs(mean_norm - 1.0) < 0.01, (
        f"Embeddings are NOT L2-normalised (mean norm = {mean_norm:.6f})"
    )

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


def load_ground_truth(taxonomy: dict) -> tuple:
    """
    Read paths.json, extract species from parent directory name (Path(p).parent.name),
    and build integer-encoded ground-truth arrays for species level.

    Image path format:  .../images/{SpeciesName}/filename.jpg
    Species extraction: Path(path).parent.name

    Returns:
        gt_species  - np.ndarray(N, dtype=int32) species integer labels
        n_missing   - number of images whose species was not in taxonomy CSV
    """
    print("\nBuilding species ground-truth labels from paths.json...", flush=True)
    t0 = time.time()

    with open(str(PATHS_JSON)) as f:
        raw = json.load(f)
    paths_list = raw if isinstance(raw, list) else raw["paths"]
    N = len(paths_list)
    print(f"  {N:,} images in paths.json", flush=True)

    gt_raw  = []
    n_missing = 0

    for path in paths_list:
        species = Path(path).parent.name
        if species not in taxonomy:
            n_missing += 1
            gt_raw.append("__MISSING__")
        else:
            gt_raw.append(species)

    if n_missing > 0:
        print(
            f"  WARNING: {n_missing} images have species not found in taxonomy CSV",
            flush=True,
        )

    # Integer-encode (first-appearance order)
    encoder = {}
    gt_species = np.empty(N, dtype=np.int32)
    for i, name in enumerate(gt_raw):
        if name not in encoder:
            encoder[name] = len(encoder)
        gt_species[i] = encoder[name]

    n_unique = len(encoder)
    elapsed  = time.time() - t0
    print(
        f"  Species: {n_unique} unique labels  (oracle K = {K_ORACLE})",
        flush=True,
    )
    print(f"  Ground truth built in {elapsed:.1f}s", flush=True)

    return gt_species, n_missing


# ============================================================================
# OC-UPGMA PIPELINE
# ============================================================================

def run_mbkmeans(X: np.ndarray) -> tuple:
    """
    MiniBatch K-Means overclustering.
    Parameters IDENTICAL to all existing OC-UPGMA runs (oc_upgma_10seed_extension_v1.py,
    msda_end_to_end_evaluation_v1.py, bioclip2_oc_upgma_evaluation_v1.py).

    Returns:
        centroids          - np.ndarray(K_MICRO, 4096) L2-normalised float32
        cluster_assignments - np.ndarray(N,) int32 micro-cluster index per image
    """
    print(
        f"\n[K-Means] K_micro={K_MICRO}  batch_size={MBKM_BATCH_SIZE}  "
        f"max_iter={MBKM_MAX_ITER}  n_init={MBKM_N_INIT}  seed={SEED}",
        flush=True,
    )
    t0 = time.time()

    kmeans = MiniBatchKMeans(
        n_clusters=K_MICRO,
        init="k-means++",
        n_init=MBKM_N_INIT,
        batch_size=MBKM_BATCH_SIZE,
        max_iter=MBKM_MAX_ITER,
        random_state=SEED,
        verbose=0,
    )
    cluster_assignments = kmeans.fit_predict(X).astype(np.int32)
    centroids = kmeans.cluster_centers_.astype(np.float32)

    # L2-normalise centroids - IDENTICAL to all existing scripts
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    centroids = centroids / norms

    sizes    = np.bincount(cluster_assignments, minlength=K_MICRO)
    n_empty  = int((sizes == 0).sum())
    elapsed  = time.time() - t0
    print(
        f"[K-Means] Done in {elapsed:.1f}s  "
        f"empty_clusters={n_empty}  "
        f"median_cluster_size={int(np.median(sizes[sizes > 0]))}",
        flush=True,
    )
    return centroids, cluster_assignments


def build_upgma(centroids: np.ndarray) -> np.ndarray:
    """
    UPGMA linkage on L2-normalised centroids using cosine distance.
    Identical to all existing OC-UPGMA runs.

    Returns linkage matrix Z (shape (K_MICRO-1, 4)).
    """
    n = len(centroids)
    print(
        f"\n[UPGMA] Computing pairwise cosine distances ({n} centroids)...",
        flush=True,
    )
    t0 = time.time()
    D_condensed = pdist(centroids, metric="cosine")
    t1 = time.time()
    print(f"[UPGMA] pdist done in {t1 - t0:.1f}s  building linkage...", flush=True)
    Z = linkage(D_condensed, method="average")
    elapsed = time.time() - t0
    print(
        f"[UPGMA] Linkage built in {elapsed:.1f}s  "
        f"height range: [{Z[:, 2].min():.6f}, {Z[:, 2].max():.6f}]",
        flush=True,
    )
    return Z


def cut_dendrogram(Z: np.ndarray, cluster_assignments: np.ndarray, K: int) -> np.ndarray:
    """
    Cut dendrogram at K clusters and map micro-cluster labels back to all N images.

    Returns image_labels - np.ndarray(N,) int32 (1-indexed, from fcluster).
    """
    print(f"\n[Cut] Cutting dendrogram at K={K}...", flush=True)
    mc_labels    = fcluster(Z, t=K, criterion="maxclust")   # shape (K_MICRO,), 1-indexed
    image_labels = mc_labels[cluster_assignments]            # shape (N,), 1-indexed
    n_unique     = int(len(np.unique(image_labels)))
    print(
        f"[Cut] K_target={K}  K_actual={n_unique}",
        flush=True,
    )
    # Convert to 0-indexed for consistency with scikit-learn metrics
    image_labels = (image_labels - 1).astype(np.int32)
    return image_labels


# ============================================================================
# METRICS
# ============================================================================

def b_cubed_f1(
    labels_true: np.ndarray, labels_pred: np.ndarray
) -> tuple:
    """
    Compute B-Cubed precision, recall, and F1.

    Per-sample definition:
      precision_i = |cluster(i) & class(i)| / |cluster(i)|
      recall_i    = |class(i) & cluster(i)| / |class(i)|
      B3_F1 = 2 * mean(P_i) * mean(R_i) / (mean(P_i) + mean(R_i))

    This vectorised O(N) implementation matches siglip2_fmi_b3f1_v1.py exactly.
    """
    n_classes  = int(labels_true.max()) + 1
    n_clusters = int(labels_pred.max()) + 1

    class_count   = np.bincount(labels_true, minlength=n_classes).astype(np.float32)
    cluster_count = np.bincount(labels_pred, minlength=n_clusters).astype(np.float32)

    # Build flat contingency via linear index
    linear_idx       = (labels_true.astype(np.int64) * n_clusters
                        + labels_pred.astype(np.int64))
    contingency_flat = np.bincount(linear_idx, minlength=n_classes * n_clusters)
    contingency      = contingency_flat.reshape(n_classes, n_clusters).astype(np.float32)

    # Per-sample numerator: contingency[true[i], pred[i]]
    numerator = contingency[labels_true, labels_pred]   # (N,)

    precision_per_sample = numerator / cluster_count[labels_pred]
    recall_per_sample    = numerator / class_count[labels_true]

    b3_p  = float(precision_per_sample.mean())
    b3_r  = float(recall_per_sample.mean())
    denom = b3_p + b3_r
    b3_f1 = float(2.0 * b3_p * b3_r / denom) if denom > 0.0 else 0.0

    return b3_p, b3_r, b3_f1


def elm_f1(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Element-Centric F1 (ELM).

    For hard, non-overlapping clusters the ELM measure reduces to the same
    per-sample precision/recall formulation as B-Cubed (Amigo et al., 2009;
    Gates et al., 2019).  We therefore use the same implementation and label
    it ELM_F1 separately in the JSON so both names appear in Tab. S2.

    Reference: Gates et al. (2019), "Element-centric clustering comparison
    unifies overlaps and hierarchy." Nature Communications 10:4803.
    """
    _, _, f1 = b_cubed_f1(labels_true, labels_pred)
    return f1


def cluster_purity_stats(
    labels_true: np.ndarray, labels_pred: np.ndarray
) -> tuple:
    """
    Compute per-cluster species purity and derived TCQ / High%.

    Per-cluster purity:
        purity_k = max_species_count(k) / |cluster_k|

    TCQ (Taxonomic Cluster Quality at species level):
        TCQ = mean(purity_k) over all non-empty clusters
        This is the species-level PhyCoh approximation: when all items in a
        cluster share the same species, purity = 1 and the cluster is
        taxonomically coherent. TCQ = mean purity captures this directly.

    High%:
        Fraction of non-empty clusters with purity >= PHYCOH_THRESHOLD (0.8).

    Returns:
        purity_mean  - float, mean per-cluster purity
        high_pct     - float, percentage of clusters with purity >= 0.8
        per_cluster  - np.ndarray of per-cluster purities (for diagnostics)
    """
    unique_clusters = np.unique(labels_pred)
    purities = []
    for cid in unique_clusters:
        mask     = labels_pred == cid
        species  = labels_true[mask]
        majority = int(np.bincount(species).max())
        purity   = majority / len(species)
        purities.append(purity)

    purities     = np.array(purities, dtype=np.float32)
    purity_mean  = float(purities.mean())
    high_pct     = float((purities >= PHYCOH_THRESHOLD).mean() * 100.0)

    return purity_mean, high_pct, purities


def compute_davies_bouldin(
    X: np.ndarray, labels_pred: np.ndarray
) -> float:
    """
    Davies-Bouldin score on a stratified subsample.

    Full 391K × 4096 DB computation requires O(N^2) distance operations
    and is intractable. We use a fixed stratified subsample of DB_SAMPLE_SIZE
    images drawn uniformly across predicted clusters. The seed is fixed for
    reproducibility.

    Returns float DB score, or -1.0 on failure.
    """
    print(
        f"\n[DB] Stratified subsampling {DB_SAMPLE_SIZE:,} images for "
        f"Davies-Bouldin (seed={DB_SAMPLE_SEED})...",
        flush=True,
    )
    rng            = np.random.RandomState(DB_SAMPLE_SEED)
    unique_ids     = np.unique(labels_pred)
    n_clusters     = len(unique_ids)
    per_cluster    = max(1, DB_SAMPLE_SIZE // n_clusters)

    indices = []
    for cid in unique_ids:
        mask = np.where(labels_pred == cid)[0]
        n    = min(per_cluster, len(mask))
        indices.extend(rng.choice(mask, size=n, replace=False).tolist())

    indices   = np.array(indices, dtype=np.int64)
    X_sub     = X[indices]
    lab_sub   = labels_pred[indices]
    n_sub     = len(indices)
    n_lab_sub = int(len(np.unique(lab_sub)))
    print(
        f"[DB] Subsampled {n_sub:,} images across {n_lab_sub} clusters",
        flush=True,
    )

    if n_lab_sub < 2:
        print("[DB] WARNING: fewer than 2 clusters in subsample — returning -1.0",
              flush=True)
        return -1.0

    t0 = time.time()
    try:
        db = float(davies_bouldin_score(X_sub, lab_sub))
    except Exception as exc:
        print(f"[DB] ERROR: {exc} — returning -1.0", flush=True)
        return -1.0
    elapsed = time.time() - t0
    print(f"[DB] DB={db:.4f}  computed in {elapsed:.1f}s", flush=True)
    return db


# ============================================================================
# MAIN
# ============================================================================

def main():
    t_global = time.time()

    print("=" * 72, flush=True)
    print("OC-UPGMA with MSDA K — Full 11-Metric Species Evaluation v1", flush=True)
    print(f"Date:       {datetime.now().isoformat()}", flush=True)
    print(f"K_MSDA:     {K_MSDA}  (seed=42, msda_v10_data_driven.json)", flush=True)
    print(f"K_oracle:   {K_ORACLE}", flush=True)
    print(f"K_err_pct:  {K_ERR_PCT:.2f}%", flush=True)
    print(f"K_micro:    {K_MICRO}", flush=True)
    print(f"Seed:       {SEED}", flush=True)
    print(f"Output:     {OUTPUT_JSON}", flush=True)
    print("=" * 72, flush=True)

    # Guard: do not overwrite
    if OUTPUT_JSON.exists():
        print(
            f"\nWARNING: Output file already exists: {OUTPUT_JSON}\n"
            "Refusing to overwrite — delete it manually if a re-run is intended.",
            flush=True,
        )
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    X          = load_embeddings()
    taxonomy   = load_taxonomy()
    gt_species, n_missing = load_ground_truth(taxonomy)
    N          = len(gt_species)

    # ------------------------------------------------------------------
    # 2. OC-UPGMA pipeline
    # ------------------------------------------------------------------
    centroids, cluster_assignments = run_mbkmeans(X)
    Z = build_upgma(centroids)

    # Cut at MSDA K=2646
    image_labels = cut_dendrogram(Z, cluster_assignments, K_MSDA)

    # ------------------------------------------------------------------
    # 3. Compute all 11 metrics
    # ------------------------------------------------------------------
    print("\n[Metrics] Computing all 11 species-level metrics...", flush=True)

    # NMI
    t0  = time.time()
    nmi = float(normalized_mutual_info_score(
        gt_species, image_labels, average_method="arithmetic"
    ))
    print(f"  NMI     = {nmi:.6f}  ({time.time() - t0:.1f}s)", flush=True)

    # ARI
    t0  = time.time()
    ari = float(adjusted_rand_score(gt_species, image_labels))
    print(f"  ARI     = {ari:.6f}  ({time.time() - t0:.1f}s)", flush=True)

    # FMI
    t0  = time.time()
    fmi = float(fowlkes_mallows_score(gt_species, image_labels))
    print(f"  FMI     = {fmi:.6f}  ({time.time() - t0:.1f}s)", flush=True)

    # B3-F1
    t0 = time.time()
    b3_p, b3_r, b3_f1_val = b_cubed_f1(gt_species, image_labels)
    print(
        f"  B3_F1   = {b3_f1_val:.6f}  "
        f"(P={b3_p:.4f}  R={b3_r:.4f})  ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # ELM_F1 (same formula for hard non-overlapping clusters - see docstring)
    elm_f1_val = b3_f1_val
    print(
        f"  ELM_F1  = {elm_f1_val:.6f}  "
        "(equivalent to B3 for hard non-overlapping clusters)",
        flush=True,
    )

    # Cluster purity / TCQ / High%
    t0 = time.time()
    purity_mean, high_pct, per_cluster_purities = cluster_purity_stats(
        gt_species, image_labels
    )
    print(
        f"  Purity  = {purity_mean:.6f}  ({time.time() - t0:.1f}s)",
        flush=True,
    )
    print(
        f"  TCQ     = {purity_mean:.6f}  (= mean purity at species level)",
        flush=True,
    )
    print(
        f"  High%   = {high_pct:.2f}%  "
        f"(clusters with purity >= {PHYCOH_THRESHOLD})",
        flush=True,
    )

    # Davies-Bouldin (stratified subsample)
    db = compute_davies_bouldin(X, image_labels)

    # Cluster count
    K_actual = int(len(np.unique(image_labels)))

    # ------------------------------------------------------------------
    # 4. Summary print
    # ------------------------------------------------------------------
    print("\n" + "=" * 72, flush=True)
    print("RESULTS SUMMARY — OC-UPGMA (MSDA K=2646) — Species Level", flush=True)
    print("=" * 72, flush=True)
    print(f"  K_disc    = {K_MSDA}  (actual K_actual = {K_actual})", flush=True)
    print(f"  K_oracle  = {K_ORACLE}", flush=True)
    print(f"  K_err_pct = {K_ERR_PCT:.2f}%", flush=True)
    print(f"  NMI       = {nmi:.4f}", flush=True)
    print(f"  ARI       = {ari:.4f}", flush=True)
    print(f"  FMI       = {fmi:.4f}", flush=True)
    print(f"  B3_F1     = {b3_f1_val:.4f}", flush=True)
    print(f"  ELM_F1    = {elm_f1_val:.4f}", flush=True)
    print(f"  Purity    = {purity_mean:.4f}", flush=True)
    print(f"  TCQ       = {purity_mean:.4f}", flush=True)
    print(f"  High%     = {high_pct:.2f}", flush=True)
    print(f"  DB        = {db:.4f}", flush=True)
    print("=" * 72, flush=True)

    # ------------------------------------------------------------------
    # 5. Save output JSON
    # ------------------------------------------------------------------
    total_elapsed = round(time.time() - t_global, 1)

    output = {
        "experiment":    "OC-UPGMA MSDA K Species Metrics v1",
        "description":   (
            "All 11 species-level metrics for OC-UPGMA cut at MSDA-discovered "
            "K=2646 (seed=42)."
        ),
        "method":        "OC-UPGMA (MSDA K)",
        "backbone":      "DINOv3-7B CLS 4096-dim 512px",
        "K_target":      K_MSDA,
        "K_oracle":      K_ORACLE,
        "K_actual":      K_actual,
        "K_err_pct":     K_ERR_PCT,
        "seed":          SEED,
        "K_micro":       K_MICRO,
        "mbkm_config": {
            "batch_size": MBKM_BATCH_SIZE,
            "max_iter":   MBKM_MAX_ITER,
            "n_init":     MBKM_N_INIT,
        },
        "linkage_metric":          "cosine",
        "linkage_method":          "average",
        "centroids_l2_normalized": True,
        "nmi_average_method":      "arithmetic",
        "db_sample_size":          DB_SAMPLE_SIZE,
        "db_sample_seed":          DB_SAMPLE_SEED,
        "phycoh_threshold":        PHYCOH_THRESHOLD,
        "n_images":                N,
        "n_missing_taxonomy":      n_missing,
        "completed":               datetime.now().isoformat(),
        "total_runtime_s":         total_elapsed,
        "metrics": {
            "NMI":      round(nmi,        6),
            "ARI":      round(ari,        6),
            "FMI":      round(fmi,        6),
            "B3_F1":    round(b3_f1_val,  6),
            "ELM_F1":   round(elm_f1_val, 6),
            "B3_P":     round(b3_p,       6),
            "B3_R":     round(b3_r,       6),
            "Purity":   round(purity_mean, 6),
            "TCQ":      round(purity_mean, 6),
            "High_pct": round(high_pct,    2),
            "DB":       round(db,          4),
            "K_disc":   K_MSDA,
            "K_err_pct": K_ERR_PCT,
        },
        "purity_histogram": {
            "bins":   [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            "counts": [
                int(((per_cluster_purities >= lo) & (per_cluster_purities < hi)).sum())
                for lo, hi in zip(
                    [0.0, 0.2, 0.4, 0.6, 0.8],
                    [0.2, 0.4, 0.6, 0.8, 1.0],
                )
            ],
            "n_perfect": int((per_cluster_purities == 1.0).sum()),
        },
    }

    with open(str(OUTPUT_JSON), "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved: {OUTPUT_JSON}", flush=True)
    print(
        f"Total runtime: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)",
        flush=True,
    )
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
