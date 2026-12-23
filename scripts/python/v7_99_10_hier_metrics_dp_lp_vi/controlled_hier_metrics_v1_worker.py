#!/usr/bin/env python3
"""
controlled_hier_metrics_v1_worker.py
======================================

Single-task worker for the hierarchical metrics array job.

Computes three hierarchy-aware evaluation metrics on OC-UPGMA dendrograms:
  - Dendrogram Purity (DP)   -- Heller & Ghahramani, NeurIPS 2005
  - Leaf Purity (LP)         -- Kobren et al., NeurIPS 2017
  - Variation of Information (VI) -- Meila, JMLR 2007

ALL metrics use oracle labels ONLY for validation (read-only).
NO oracle K is ever passed into any clustering call.
Clustering is fully unsupervised (K_micro MiniBatchKMeans + UPGMA linkage).

Usage:
    python3 -u controlled_hier_metrics_v1_worker.py \
        --backbone-idx N --dataset fish --seed S --output-dir DIR

Task index to (backbone_idx, dataset, seed) mapping:
  Tasks 0-7:  single-seed, one per backbone (see FISH_BACKBONES below)
  Tasks 9-12: DINOv3-7B Fish, additional seeds [123, 456, 789, 1024]

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import argparse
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

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# PATHS
# ============================================================================

BASE = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings")

# Ground-truth metadata
PATHS_JSON = BASE / "dinov3_7b_ssl_v2.3_512px" / "paths.json"
TAXONOMY_CSV = BASE / "metadata" / "species_order_mapping_dual_taxonomy.csv"

# ============================================================================
# BACKBONE REGISTRY  (index → embedding path, name, K_micro)
# NOTE: bioclip2_embeddings_dinov3_order.npy is the file aligned to
# the DINOv3 paths.json ordering - identical to what bioclip2_oc_upgma_v1 used.
# ============================================================================

FISH_BACKBONES = [
    {
        "idx": 0, "key": "splus", "name": "DINOv3-S+",
        "emb_path": BASE / "dinov3_splus_ssl_v2.3_512px" / "cls_embeddings.npy",
        "K_micro": 5000,
    },
    {
        "idx": 1, "key": "base", "name": "DINOv3-Base",
        "emb_path": BASE / "dinov3_base_ssl_v2.3_512px" / "cls_embeddings.npy",
        "K_micro": 5000,
    },
    {
        "idx": 2, "key": "large", "name": "DINOv3-Large",
        "emb_path": BASE / "dinov3_large_ssl_v2.3_512px" / "cls_embeddings.npy",
        "K_micro": 5000,
    },
    {
        "idx": 3, "key": "hplus", "name": "DINOv3-H+",
        "emb_path": BASE / "dinov3_hplus_ssl_v2.3_512px" / "cls_embeddings.npy",
        "K_micro": 5000,
    },
    {
        "idx": 4, "key": "7b", "name": "DINOv3-7B",
        "emb_path": BASE / "dinov3_7b_ssl_v2.3_512px" / "cls_embeddings.npy",
        "K_micro": 5000,
    },
    {
        "idx": 5, "key": "dinov2g", "name": "DINOv2-g/14",
        "emb_path": BASE / "dinov2_giant_reg_518px" / "cls_embeddings.npy",
        "K_micro": 5000,
    },
    {
        "idx": 6, "key": "bioclip2", "name": "BioCLIP-2",
        # bioclip2_embeddings_dinov3_order.npy is aligned to DINOv3 paths.json order
        "emb_path": BASE / "bioclip2" / "bioclip2_embeddings_dinov3_order.npy",
        "K_micro": 5000,
    },
    {
        "idx": 7, "key": "bioclip", "name": "BioCLIP",
        "emb_path": BASE / "bioclip" / "bioclip_embeddings_merged.npy",
        "K_micro": 5000,
    },
]

# Fish levels and oracle K (Betancur-R 2017 / Family_Updated)
FISH_LEVELS = ["order", "family", "genus", "species"]
FISH_ORACLE_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}

MBKM_BATCH_SIZE = 10000
MBKM_MAX_ITER = 300


# ============================================================================
# GROUND-TRUTH LOADING - FISH
# ============================================================================

def load_fish_gt():
    """
    Load DINOv3 paths.json + taxonomy CSV.
    Returns dict level -> np.array(int32), shape (391374,).
    """
    import csv

    print("Loading fish ground-truth labels...", flush=True)
    t0 = time.time()

    with open(PATHS_JSON) as f:
        raw = json.load(f)
    paths_list = raw if isinstance(raw, list) else raw["paths"]
    N = len(paths_list)
    print(f"  {N:,} image paths", flush=True)

    taxonomy = {}
    with open(TAXONOMY_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row["Species"]
            taxonomy[sp] = {
                "order": row["Order_BetancurR2017"],
                "family": row["Family_Updated"],
                "genus": row["Genus"],
            }
    print(f"  {len(taxonomy)} species in taxonomy CSV", flush=True)

    label_strs = {level: [] for level in FISH_LEVELS}
    n_missing = 0
    for path in paths_list:
        sp = Path(path).parent.name
        if sp not in taxonomy:
            n_missing += 1
            for level in FISH_LEVELS:
                label_strs[level].append("__MISSING__")
        else:
            txn = taxonomy[sp]
            label_strs["species"].append(sp)
            label_strs["genus"].append(txn["genus"])
            label_strs["family"].append(txn["family"])
            label_strs["order"].append(txn["order"])

    if n_missing > 0:
        print(f"  WARNING: {n_missing} images not in taxonomy (marked MISSING)", flush=True)

    # Convert to integer arrays
    gt_int = {}
    for level in FISH_LEVELS:
        unique = {v: i for i, v in enumerate(sorted(set(label_strs[level])))}
        gt_int[level] = np.array([unique[s] for s in label_strs[level]], dtype=np.int32)
        K_actual = len(unique)
        print(f"  {level}: K_actual={K_actual}", flush=True)

    print(f"  Ground-truth loaded in {time.time()-t0:.1f}s", flush=True)
    return gt_int


# ============================================================================
# OVERCLUSTERING + UPGMA LINKAGE
# ============================================================================

def compute_linkage(X, K_micro, seed):
    """
    Run MiniBatchKMeans overclustering then UPGMA linkage on centroids.
    Returns: (linkage_matrix Z, micro_labels)
    ORACLE-K ISOLATION: K_micro is a fixed overclustering constant.
    It is NOT derived from any oracle_K value and is never modified by
    ground-truth labels. Oracle K is used exclusively in metric computation.
    """
    t0 = time.time()
    print(f"  MiniBatchKMeans K_micro={K_micro}, seed={seed}...", flush=True)
    km = MiniBatchKMeans(
        n_clusters=K_micro,
        random_state=seed,
        batch_size=MBKM_BATCH_SIZE,
        n_init=3,
        max_iter=MBKM_MAX_ITER,
        init="k-means++",
    )
    micro = km.fit_predict(X)
    centroids = km.cluster_centers_
    print(f"    KMeans done in {time.time()-t0:.0f}s", flush=True)

    t1 = time.time()
    print("  Computing pairwise cosine distances on centroids...", flush=True)
    dists = pdist(centroids, metric="cosine")
    print(f"    pdist done in {time.time()-t1:.0f}s", flush=True)

    t2 = time.time()
    print("  UPGMA linkage...", flush=True)
    Z = linkage(dists, method="average")
    print(f"    linkage done in {time.time()-t2:.0f}s", flush=True)

    return Z, micro


# ============================================================================
# METRIC 1: DENDROGRAM PURITY (DP)
# Heller & Ghahramani, NeurIPS 2005
# ============================================================================

def dendrogram_purity(Z, micro, gt_level, n_leaves):
    """
    Compute Dendrogram Purity at the MICRO level (centroid tree).

    For each pair of same-class leaves, find their LCA in Z.
    DP = mean over all such pairs of (# same-class leaves in LCA subtree
                                     / total leaves in LCA subtree).

    Implementation uses the compact N-1 merge tree. Nodes are:
      0..K_micro-1  = leaf nodes
      K_micro..2K_micro-2 = internal nodes (merge i = K_micro + i)

    For tractability on K_micro=5000, we aggregate at centroid level:
    each centroid i gets a MAJORITY class label from its member images.
    DP is then computed exactly on the K_micro-leaf tree.

    Returns float in [0, 1].
    """
    t0 = time.time()
    K = n_leaves  # number of micro-clusters
    N_merges = K - 1

    # Build majority-vote centroid labels from image labels
    print("    Building centroid labels (majority vote)...", flush=True)
    centroid_labels = np.full(K, -1, dtype=np.int64)
    for c in range(K):
        mask = micro == c
        if mask.sum() == 0:
            continue
        vals, counts = np.unique(gt_level[mask], return_counts=True)
        centroid_labels[c] = vals[np.argmax(counts)]

    # Build subtree leaf-label counts via bottom-up traversal
    # subtree_counts[node] = dict class -> count
    from collections import defaultdict

    # Use list of dicts for speed
    subtree = [None] * (2 * K - 1)
    for i in range(K):
        subtree[i] = defaultdict(int)
        subtree[i][centroid_labels[i]] = 1

    for i, (a, b, _, _) in enumerate(Z):
        node_id = K + i
        a, b = int(a), int(b)
        merged = defaultdict(int)
        for cls, cnt in subtree[a].items():
            merged[cls] += cnt
        for cls, cnt in subtree[b].items():
            merged[cls] += cnt
        subtree[node_id] = merged
        # Free children to save memory
        subtree[a] = None
        subtree[b] = None

    # Re-run to keep subtrees (needed for LCA queries)
    # More memory-efficient: for DP we need each node's subtree sizes.
    # Store: subtree_size[node], subtree_max_class_count[node]
    subtree_size = np.zeros(2 * K - 1, dtype=np.int64)
    subtree_best = np.zeros(2 * K - 1, dtype=np.int64)  # majority count in subtree

    for i in range(K):
        subtree_size[i] = 1
        subtree_best[i] = 1  # majority in single leaf is always itself

    for i, (a, b, _, _) in enumerate(Z):
        node_id = K + i
        a, b = int(a), int(b)
        subtree_size[node_id] = subtree_size[a] + subtree_size[b]
        # We need class-level counts - recompute with temporary dict
        pass  # handled below

    # Efficient DP: iterate over pairs by walking up the merge tree
    # For K=5000 leaves, exact O(K^2) is 25M pairs -- feasible in ~30s.
    # Build parent array for O(K) LCA lookups.
    parent = np.full(2 * K - 1, -1, dtype=np.int64)
    for i, (a, b, _, _) in enumerate(Z):
        node_id = K + i
        parent[int(a)] = node_id
        parent[int(b)] = node_id

    # Depth array for LCA
    depth = np.zeros(2 * K - 1, dtype=np.int32)
    for i in range(K):
        node = i
        d = 0
        while parent[node] != -1:
            node = parent[node]
            d += 1
        depth[i] = d

    # Rebuild class-aware subtree counts (compact: total + majority)
    subtree_majority = np.zeros(2 * K - 1, dtype=np.int64)
    for i in range(K):
        subtree_majority[i] = 1

    # Each internal node: majority = max children's majority + class merges
    # We need per-class counts per subtree for strict DP
    # For large K, store as arrays: subtree_class_counts[node] = Counter
    # Re-build with full counters
    node_counts = [None] * (2 * K - 1)
    for i in range(K):
        d = defaultdict(int)
        d[int(centroid_labels[i])] = 1
        node_counts[i] = d

    for i, (a, b, _, _) in enumerate(Z):
        node_id = K + i
        a, b = int(a), int(b)
        merged = defaultdict(int)
        for cls, cnt in node_counts[a].items():
            merged[cls] += cnt
        for cls, cnt in node_counts[b].items():
            merged[cls] += cnt
        node_counts[node_id] = merged
        node_counts[a] = None  # free
        node_counts[b] = None

    # LCA function using depth + parent climbing
    def lca(u, v):
        while depth[u] > depth[v]:
            u = parent[u]
        while depth[v] > depth[u]:
            v = parent[v]
        while u != v:
            u = parent[u]
            v = parent[v]
        return u

    # Rebuild node_counts again (needed after freeing)
    node_counts2 = [None] * (2 * K - 1)
    for i in range(K):
        d = defaultdict(int)
        d[int(centroid_labels[i])] = 1
        node_counts2[i] = d

    for i, (a, b, _, _) in enumerate(Z):
        node_id = K + i
        a, b = int(a), int(b)
        merged = defaultdict(int)
        if node_counts2[a]:
            for cls, cnt in node_counts2[a].items():
                merged[cls] += cnt
        if node_counts2[b]:
            for cls, cnt in node_counts2[b].items():
                merged[cls] += cnt
        node_counts2[node_id] = merged

    # Rebuild size array
    sizes = np.zeros(2 * K - 1, dtype=np.int64)
    for i in range(K):
        sizes[i] = 1
    for i, (a, b, _, _) in enumerate(Z):
        node_id = K + i
        sizes[node_id] = sizes[int(a)] + sizes[int(b)]

    # Group leaf indices by centroid class
    classes = np.unique(centroid_labels[centroid_labels >= 0])
    dp_sum = 0.0
    n_pairs = 0

    for cls in classes:
        leaves_in_class = np.where(centroid_labels == cls)[0]
        n_c = len(leaves_in_class)
        if n_c < 2:
            continue
        # All pairs within class
        for i in range(n_c):
            for j in range(i + 1, n_c):
                u = leaves_in_class[i]
                v = leaves_in_class[j]
                anc = lca(u, v)
                sz = sizes[anc]
                # Count class members in subtree
                counts_at_anc = node_counts2[anc] if node_counts2[anc] else {}
                cls_cnt = counts_at_anc.get(int(cls), 0)
                dp_sum += cls_cnt / sz
                n_pairs += 1

    dp = dp_sum / n_pairs if n_pairs > 0 else float("nan")
    print(f"    DP = {dp:.4f} ({n_pairs:,} pairs, {time.time()-t0:.0f}s)", flush=True)
    return float(dp)


# ============================================================================
# METRIC 2: LEAF PURITY (LP)
# Kobren et al., NeurIPS 2017
# ============================================================================

def leaf_purity(Z, micro, gt_level, n_leaves):
    """
    Leaf Purity: for each leaf node l, compute purity of its parent's subtree.
    LP = mean over all leaves of (majority_class_count_in_parent_subtree
                                 / total_leaves_in_parent_subtree)

    Uses centroid-level majority labels (same as DP above).
    Returns float in [0, 1].
    """
    t0 = time.time()
    K = n_leaves

    # Majority-vote centroid labels
    centroid_labels = np.full(K, -1, dtype=np.int64)
    for c in range(K):
        mask = micro == c
        if mask.sum() == 0:
            continue
        vals, counts = np.unique(gt_level[mask], return_counts=True)
        centroid_labels[c] = vals[np.argmax(counts)]

    # Build parent and size + per-class counts
    from collections import defaultdict

    parent = np.full(2 * K - 1, -1, dtype=np.int64)
    sizes = np.zeros(2 * K - 1, dtype=np.int64)
    for i in range(K):
        sizes[i] = 1
    node_counts = [None] * (2 * K - 1)
    for i in range(K):
        d = defaultdict(int)
        d[int(centroid_labels[i])] = 1
        node_counts[i] = d

    for i, (a, b, _, _) in enumerate(Z):
        node_id = K + i
        a, b = int(a), int(b)
        parent[a] = node_id
        parent[b] = node_id
        sizes[node_id] = sizes[a] + sizes[b]
        merged = defaultdict(int)
        for cls, cnt in node_counts[a].items():
            merged[cls] += cnt
        for cls, cnt in node_counts[b].items():
            merged[cls] += cnt
        node_counts[node_id] = merged

    # Leaf purity: for each leaf, look at its parent subtree
    lp_sum = 0.0
    n_valid = 0
    for i in range(K):
        if centroid_labels[i] < 0:
            continue
        par = parent[i]
        if par < 0:
            continue  # root has no parent; skip (only happens at root leaf)
        par_counts = node_counts[par]
        par_sz = sizes[par]
        majority_cnt = max(par_counts.values()) if par_counts else 0
        lp_sum += majority_cnt / par_sz
        n_valid += 1

    lp = lp_sum / n_valid if n_valid > 0 else float("nan")
    print(f"    LP = {lp:.4f} ({n_valid:,} leaves, {time.time()-t0:.0f}s)", flush=True)
    return float(lp)


# ============================================================================
# METRIC 3: VARIATION OF INFORMATION (VI)
# Meila, JMLR 2007 -- applied at each dendrogram cut level
# ============================================================================

def variation_of_information(Z, micro, gt_level, oracle_K):
    """
    Variation of Information between the dendrogram partition cut at
    oracle_K clusters and the oracle ground-truth partition.

    VI(C, C') = H(C|C') + H(C'|C) = H(C) + H(C') - 2 MI(C, C')

    The cut is performed with criterion='maxclust', t=oracle_K.
    oracle_K is used ONLY to select the cut level for VI computation -
    it is NOT used during clustering.

    Returns float >= 0 (in nats). Lower is better.
    """
    from scipy.cluster.hierarchy import fcluster
    from scipy.stats import entropy

    cut = fcluster(Z, t=oracle_K, criterion="maxclust")
    pred_at_image = cut[micro]  # map centroid labels back to images

    # Compute VI using contingency matrix
    N = len(gt_level)
    classes_true = np.unique(gt_level)
    classes_pred = np.unique(pred_at_image)

    # Build contingency
    from sklearn.metrics import mutual_info_score, normalized_mutual_info_score
    # Use MI directly from sklearn for stability
    mi = float(mutual_info_score(gt_level, pred_at_image))

    # H(C) and H(C')
    def entropy_nats(labels):
        _, counts = np.unique(labels, return_counts=True)
        p = counts / len(labels)
        return float(-np.sum(p * np.log(p + 1e-300)))

    h_true = entropy_nats(gt_level)
    h_pred = entropy_nats(pred_at_image)
    vi = h_true + h_pred - 2.0 * mi
    vi = max(0.0, vi)  # numerical floor
    return float(vi)


# ============================================================================
# MAIN WORKER
# ============================================================================

def run_task(backbone_cfg, dataset, seed, output_dir):
    """Execute one (backbone, dataset, seed) task and write JSON."""
    t_start = time.time()
    name = backbone_cfg["name"]
    key = backbone_cfg["key"]
    emb_path = backbone_cfg["emb_path"]
    K_micro = backbone_cfg["K_micro"]

    print(f"\n{'='*70}", flush=True)
    print(f"Task: backbone={name}, dataset={dataset}, seed={seed}", flush=True)
    print(f"Embedding: {emb_path}", flush=True)
    print(f"K_micro={K_micro} (fixed overclustering constant)", flush=True)
    print(f"{'='*70}", flush=True)

    # Output JSON path
    out_json = Path(output_dir) / f"metrics_b{key}_{dataset}_s{seed}.json"
    if out_json.exists():
        print(f"Output already exists: {out_json} -- skipping.", flush=True)
        return

    # Load embeddings
    print("\nLoading embeddings...", flush=True)
    t0 = time.time()
    if not Path(str(emb_path)).exists():
        raise FileNotFoundError(f"Embedding not found: {emb_path}")
    X = np.load(str(emb_path), mmap_mode="r").astype(np.float32)
    print(f"  Shape: {X.shape}, dtype: {X.dtype}", flush=True)
    # Sanity: check L2 normalization (sample 1000 rows)
    sample_norms = np.linalg.norm(X[:1000], axis=1)
    print(f"  L2 norm sample: mean={sample_norms.mean():.4f}, std={sample_norms.std():.4f}",
          flush=True)
    print(f"  Loaded in {time.time()-t0:.1f}s", flush=True)

    # Load ground truth
    if dataset == "fish":
        gt_int = load_fish_gt()
        levels = FISH_LEVELS
        oracle_k = FISH_ORACLE_K
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Compute linkage
    # ORACLE-K ISOLATION CONFIRMATION:
    # compute_linkage() receives ONLY K_micro (fixed constant) and seed.
    # It has no access to oracle_K, gt_int, or any label data.
    print(f"\nComputing OC-UPGMA linkage (seed={seed})...", flush=True)
    Z, micro = compute_linkage(X, K_micro, seed)

    n_leaves = K_micro  # number of micro-clusters
    print(f"  Linkage matrix shape: {Z.shape}", flush=True)

    # Compute metrics per level
    results_per_level = {}
    for level in levels:
        print(f"\n--- Level: {level} ---", flush=True)
        gt_lev = gt_int[level]
        K_oracle = oracle_k[level]

        # DP and LP: oracle labels used for VALIDATION ONLY (read-only)
        dp = dendrogram_purity(Z, micro, gt_lev, n_leaves)
        lp = leaf_purity(Z, micro, gt_lev, n_leaves)

        # VI: oracle_K used ONLY to select the dendrogram cut level
        vi = variation_of_information(Z, micro, gt_lev, K_oracle)

        results_per_level[level] = {
            "K_oracle": K_oracle,
            "dendrogram_purity": dp,
            "leaf_purity": lp,
            "variation_of_information_nats": vi,
        }
        print(f"  DP={dp:.4f}  LP={lp:.4f}  VI={vi:.4f} nats", flush=True)

    elapsed = time.time() - t_start
    output = {
        "backbone": name,
        "backbone_key": key,
        "dataset": dataset,
        "seed": seed,
        "K_micro": K_micro,
        "embedding_path": str(emb_path),
        "embedding_shape": list(X.shape),
        "levels": levels,
        "results": results_per_level,
        "elapsed_seconds": round(elapsed, 1),
        "completed": datetime.utcnow().isoformat(),
        "oracle_k_isolation": (
            "CONFIRMED: oracle_K never passed to clustering. "
            "K_micro is a fixed constant. Oracle labels used read-only."
        ),
    }

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {out_json}", flush=True)
    print(f"Total elapsed: {elapsed/60:.1f} min", flush=True)


# ============================================================================
# ARGUMENT PARSING
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Hierarchical metrics worker (DP, LP, VI)")
    p.add_argument("--backbone-idx", type=int, required=True,
                   help="Backbone index 0-7")
    p.add_argument("--dataset", choices=["fish"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()

    if 0 <= args.backbone_idx <= 7:
        backbone_cfg = dict(FISH_BACKBONES[args.backbone_idx])
        assert args.dataset == "fish", "backbone_idx 0-7 is Fish only"
    else:
        raise ValueError(f"backbone_idx must be 0-7, got {args.backbone_idx}")

    run_task(backbone_cfg, args.dataset, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
