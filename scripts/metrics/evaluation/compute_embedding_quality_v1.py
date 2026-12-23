#!/usr/bin/env python3
"""
Embedding Quality Metrics V1 - Backbone Comparison (DINOv3-7B vs DINOv2-g)
==========================================================================

Clustering-independent metrics that measure the embedding space itself.
These explain WHY DINOv3-7B clusters better: it has better taxonomic
structure baked into its representation.

Three modes:
  --mode fast    : RankMe, Triplet Acc, Discriminability, CPCC, Alignment,
                   Uniformity, Hubness, Isotropy  (~15min/backbone)
  --mode slow    : FAISS kNN → kNN@1/@5, NDCG@k, MAP@k  (~4h for DINOv2-g)
  --mode merge   : Combine fast+slow JSONs → comparison CSV + report

Usage:
  python3 compute_embedding_quality_v1.py --mode fast --backbone dinov3
  python3 compute_embedding_quality_v1.py --mode fast --backbone dinov2g
  python3 compute_embedding_quality_v1.py --mode slow --backbone dinov3
  python3 compute_embedding_quality_v1.py --mode slow --backbone dinov2g
  python3 compute_embedding_quality_v1.py --mode merge

Author: Ricardo J. M. Veiga
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist
from scipy.stats import skew

# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION")
EMBEDDINGS_BASE = ROOT / "00_embeddings"
DUAL_TAXONOMY_CSV = EMBEDDINGS_BASE / "metadata" / "species_order_mapping_dual_taxonomy.csv"

# Backbone configurations
BACKBONES = {
    "dinov3": {
        "label": "DINOv3-7B",
        "emb_dir": EMBEDDINGS_BASE / "dinov3_7b_ssl_v2.3_512px",
        "emb_file": EMBEDDINGS_BASE / "dinov3_7b_ssl_v2.3_512px" / "cls_embeddings.npy",
        "paths_json": EMBEDDINGS_BASE / "dinov3_7b_ssl_v2.3_512px" / "paths.json",
        "knn_cache_idx": EMBEDDINGS_BASE / "dinov3_7b_ssl_v2.3_512px" / "cache" / "knn_idx_k21.npy",
        "knn_cache_sims": EMBEDDINGS_BASE / "dinov3_7b_ssl_v2.3_512px" / "cache" / "knn_sims_k21.npy",
        "dim": 4096,
    },
    "dinov2g": {
        "label": "DINOv2-g",
        "emb_dir": EMBEDDINGS_BASE / "dinov2_giant_reg_518px",
        "emb_file": EMBEDDINGS_BASE / "dinov2_giant_reg_518px" / "cls_embeddings.npy",
        "paths_json": EMBEDDINGS_BASE / "dinov2_giant_reg_518px" / "paths.json",
        "knn_cache_idx": None,  # No cache yet
        "knn_cache_sims": None,
        "dim": 1536,
    },
}

# Output directories
OUTPUT_DIR = ROOT / "metrics" / "results" / "embedding_quality"
KNN_CACHE_DIR = OUTPUT_DIR / "knn_cache"
REPORT_FILE = ROOT / "reports" / "EmbeddingQuality-DINOv3_7B-vs-DINOv2g.md"

SEED = 42

logger = logging.getLogger("embedding_quality")


# =============================================================================
# DATA LOADING
# =============================================================================

def load_paths_json(paths_json: Path) -> List[str]:
    """Load paths.json → list of image paths in embedding order."""
    with open(paths_json) as f:
        return json.load(f)


def build_taxonomy_lookup() -> Dict[str, Dict[str, str]]:
    """Build species→{genus, family, order_betancur, order_ecof} from dual-taxonomy CSV."""
    lookup = {}
    with open(DUAL_TAXONOMY_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row['Species']
            lookup[sp] = {
                'genus': row['Genus'],
                'family': row['Family_Updated'],
                'order_betancur': row['Order_BetancurR2017'],
                'order_ecof': row['Order_ECoF2026'],
            }
    return lookup


def build_taxonomy_arrays(paths: List[str], lookup: Dict) -> Dict[str, np.ndarray]:
    """Build per-image taxonomy label arrays."""
    species_names = [p.split('/')[-2] for p in paths]
    species_arr = np.array(species_names)
    genus_arr = np.array([lookup.get(sp, {}).get('genus', sp.split()[0]) for sp in species_names])
    family_arr = np.array([lookup.get(sp, {}).get('family', 'UNKNOWN') for sp in species_names])
    order_arr = np.array([lookup.get(sp, {}).get('order_betancur', 'UNKNOWN') for sp in species_names])
    return {
        'species': species_arr,
        'genus': genus_arr,
        'family': family_arr,
        'order': order_arr,
    }


def compute_species_centroids(embeddings: np.ndarray, species_arr: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Compute L2-normalized species centroids."""
    unique_species = sorted(set(species_arr))
    sp_to_idx = {sp: np.where(species_arr == sp)[0] for sp in unique_species}

    centroids = []
    valid_species = []
    for sp in unique_species:
        idx = sp_to_idx[sp]
        if len(idx) >= 1:
            centroid = embeddings[idx].mean(axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 1e-8:
                centroid = centroid / norm
            centroids.append(centroid)
            valid_species.append(sp)

    return np.array(centroids, dtype=np.float32), valid_species


# =============================================================================
# FAST METRICS
# =============================================================================

def compute_rankme(embeddings: np.ndarray, seed: int = SEED, n_sample: int = 5000) -> dict:
    """
    RankMe: effective rank via exp(entropy of normalized singular values).
    Garrido et al., ICML 2023.
    """
    rng = np.random.default_rng(seed)
    n = min(len(embeddings), n_sample)
    idx = rng.choice(len(embeddings), size=n, replace=False)
    sub = embeddings[idx]

    _, sigma, _ = np.linalg.svd(sub, full_matrices=False)
    epsilon = 1e-7
    p = sigma / (sigma.sum() + epsilon)
    p = p[p > epsilon]
    entropy = -np.sum(p * np.log(p))
    rankme = float(np.exp(entropy))

    # Cumulative variance for 90%/99% dims
    cumvar = np.cumsum(sigma ** 2) / np.sum(sigma ** 2)
    dim90 = int(np.searchsorted(cumvar, 0.9) + 1)
    dim99 = int(np.searchsorted(cumvar, 0.99) + 1)

    return {
        "rankme": rankme,
        "rankme_pct": rankme / sub.shape[1] * 100,
        "dim_90pct_var": dim90,
        "dim_99pct_var": dim99,
        "embedding_dim": int(sub.shape[1]),
        "n_samples": n,
    }


def compute_triplet_accuracy(embeddings: np.ndarray, tax_arrays: Dict[str, np.ndarray],
                              seed: int = SEED, n_triplets: int = 50000) -> dict:
    """
    Hierarchical triplet accuracy at species/genus/family levels.
    Anchor-Positive-Negative with cosine distance.
    """
    rng = np.random.default_rng(seed)
    N = len(embeddings)

    # Triplet levels: (group_col, fine_col) - positive = same group, negative = diff group
    triplet_levels = {
        "species_same_genus_vs_diff": ("genus", "species"),
        "genus_same_family_vs_diff": ("family", "genus"),
        "family_same_order_vs_diff": ("order", "family"),
    }

    results = {}
    for level_name, (group_key, _fine_key) in triplet_levels.items():
        group_labels = tax_arrays[group_key]
        correct = 0
        total = 0

        for _ in range(n_triplets):
            anchor = rng.integers(N)
            anchor_group = group_labels[anchor]

            pos_mask = np.where(group_labels == anchor_group)[0]
            pos_mask = pos_mask[pos_mask != anchor]
            if len(pos_mask) == 0:
                continue

            neg_mask = np.where(group_labels != anchor_group)[0]
            if len(neg_mask) == 0:
                continue

            pos = rng.choice(pos_mask)
            neg = rng.choice(neg_mask)

            # Cosine distance (embeddings are L2-normalized → 1 - dot)
            d_pos = 1.0 - float(np.dot(embeddings[anchor], embeddings[pos]))
            d_neg = 1.0 - float(np.dot(embeddings[anchor], embeddings[neg]))

            if d_pos < d_neg:
                correct += 1
            total += 1

        acc = correct / total if total > 0 else 0.0
        results[level_name] = acc

    return results


def compute_discriminability(centroids: np.ndarray, species_names: List[str],
                              lookup: Dict, seed: int = SEED, n_pairs: int = 2000) -> dict:
    """
    Per-level discriminability: mean_inter - mean_intra cosine distance.
    Computed on species centroids at genus/family/order levels.
    """
    rng = np.random.default_rng(seed)

    # Build label arrays for centroids
    genus_labels = np.array([lookup.get(sp, {}).get('genus', '?') for sp in species_names])
    family_labels = np.array([lookup.get(sp, {}).get('family', '?') for sp in species_names])
    order_labels = np.array([lookup.get(sp, {}).get('order_betancur', '?') for sp in species_names])

    # Pairwise cosine distance matrix on centroids
    n_centroids = len(centroids)
    if n_centroids < 3:
        return {}

    cos_dist = 1.0 - (centroids @ centroids.T)

    results = {}
    for level_name, labels in [("genus", genus_labels), ("family", family_labels), ("order", order_labels)]:
        unique_labels = np.unique(labels)
        label_to_indices = {lbl: np.where(labels == lbl)[0] for lbl in unique_labels}

        intra_dists = []
        inter_dists = []

        # Sample intra-class pairs
        for _ in range(n_pairs):
            lbl = rng.choice(unique_labels)
            idx = label_to_indices[lbl]
            if len(idx) < 2:
                continue
            i, j = rng.choice(idx, size=2, replace=False)
            intra_dists.append(cos_dist[i, j])

        # Sample inter-class pairs
        for _ in range(n_pairs):
            lbl1, lbl2 = rng.choice(unique_labels, size=2, replace=False)
            i = rng.choice(label_to_indices[lbl1])
            j = rng.choice(label_to_indices[lbl2])
            inter_dists.append(cos_dist[i, j])

        if intra_dists and inter_dists:
            intra_mean = float(np.mean(intra_dists))
            inter_mean = float(np.mean(inter_dists))
            results[level_name] = {
                "intra_mean": intra_mean,
                "inter_mean": inter_mean,
                "discriminability": inter_mean - intra_mean,
                "separation_ratio": inter_mean / (intra_mean + 1e-10),
            }

    return results


def compute_cpcc(centroids: np.ndarray, species_names: List[str],
                  lookup: Dict) -> dict:
    """
    Cophenetic Correlation Coefficient (CPCC) for species/genus/family centroids.
    Ward and Average linkage.
    """
    results = {}

    if len(centroids) < 3:
        return results

    # Species-level
    dist_vec = pdist(centroids, metric="cosine")
    for method in ["ward", "average"]:
        Z = linkage(dist_vec, method=method)
        cpcc_val, _ = cophenet(Z, dist_vec)
        results[f"species_{method}"] = float(cpcc_val)

    # Genus-level centroids
    genus_labels = np.array([lookup.get(sp, {}).get('genus', '?') for sp in species_names])
    unique_genera = sorted(set(genus_labels))
    if len(unique_genera) >= 3:
        genus_centroids = []
        for g in unique_genera:
            mask = genus_labels == g
            gc = centroids[mask].mean(axis=0)
            norm = np.linalg.norm(gc)
            if norm > 1e-8:
                gc = gc / norm
            genus_centroids.append(gc)
        g_dist = pdist(np.array(genus_centroids), metric="cosine")
        g_Z = linkage(g_dist, method="ward")
        cpcc_genus, _ = cophenet(g_Z, g_dist)
        results["genus_ward"] = float(cpcc_genus)

    # Family-level centroids
    family_labels = np.array([lookup.get(sp, {}).get('family', '?') for sp in species_names])
    unique_families = sorted(set(family_labels))
    if len(unique_families) >= 3:
        family_centroids = []
        for f in unique_families:
            mask = family_labels == f
            fc = centroids[mask].mean(axis=0)
            norm = np.linalg.norm(fc)
            if norm > 1e-8:
                fc = fc / norm
            family_centroids.append(fc)
        f_dist = pdist(np.array(family_centroids), metric="cosine")
        f_Z = linkage(f_dist, method="ward")
        cpcc_family, _ = cophenet(f_Z, f_dist)
        results["family_ward"] = float(cpcc_family)

    return results


def compute_alignment_uniformity(embeddings: np.ndarray, tax_arrays: Dict[str, np.ndarray],
                                  seed: int = SEED) -> dict:
    """
    Alignment & Uniformity (Wang & Isola, ICML 2020).
    Alignment: mean L2² between same-species pairs (lower = better).
    Uniformity: log(mean(exp(-2·||x-y||²))) over random pairs (lower = better).
    """
    rng = np.random.default_rng(seed)
    species_arr = tax_arrays['species']
    N = len(embeddings)

    # Build species→indices map
    unique_sp = sorted(set(species_arr))
    sp_to_idx = {sp: np.where(species_arr == sp)[0] for sp in unique_sp}
    # Filter to species with >=2 images
    multi_sp = [sp for sp in unique_sp if len(sp_to_idx[sp]) >= 2]

    # Alignment: 2000 same-species pairs
    align_dists = []
    for _ in range(2000):
        sp = rng.choice(multi_sp)
        idxs = sp_to_idx[sp]
        i, j = rng.choice(idxs, size=2, replace=False)
        dist_sq = float(np.sum((embeddings[i] - embeddings[j]) ** 2))
        align_dists.append(dist_sq)

    alignment = float(np.mean(align_dists))

    # Uniformity: 3000 random samples, pairwise
    n_unif = min(N, 3000)
    unif_idx = rng.choice(N, size=n_unif, replace=False)
    unif_emb = embeddings[unif_idx]

    # Pairwise squared L2 distances (upper triangle)
    pdists_sq = np.sum((unif_emb[:, None, :] - unif_emb[None, :, :]) ** 2, axis=-1)
    triu_idx = np.triu_indices(n_unif, k=1)
    pdists_sq_flat = pdists_sq[triu_idx]
    uniformity = float(np.log(np.mean(np.exp(-2.0 * pdists_sq_flat))))

    return {
        "alignment": alignment,
        "uniformity": uniformity,
    }


def compute_hubness(embeddings: np.ndarray, seed: int = SEED,
                     n_sample: int = 5000, k: int = 10) -> dict:
    """
    Hubness analysis: k-occurrence skewness (Radovanovic et al., 2010).
    High skewness → some points are "hubs" that dominate kNN lists.
    """
    rng = np.random.default_rng(seed)
    N = len(embeddings)
    n = min(N, n_sample)
    idx = rng.choice(N, size=n, replace=False) if N > n else np.arange(N)

    hub_emb = embeddings[idx]
    # Cosine similarity (embeddings are L2-normalized)
    sim_matrix = hub_emb @ hub_emb.T
    np.fill_diagonal(sim_matrix, -np.inf)

    k_actual = min(k, n - 1)
    top_k = np.argsort(sim_matrix, axis=1)[:, -k_actual:]

    k_occurrences = np.bincount(top_k.ravel(), minlength=n)
    hubness_skewness = float(skew(k_occurrences))

    threshold_hub = np.mean(k_occurrences) + 2 * np.std(k_occurrences)
    n_hubs = int(np.sum(k_occurrences > threshold_hub))
    n_antihubs = int(np.sum(k_occurrences == 0))

    return {
        "skewness": hubness_skewness,
        "mean_k_occ": float(np.mean(k_occurrences)),
        "std_k_occ": float(np.std(k_occurrences)),
        "n_hubs": n_hubs,
        "n_antihubs": n_antihubs,
        "hub_pct": n_hubs / n * 100,
        "antihub_pct": n_antihubs / n * 100,
        "k": k_actual,
        "n_samples": n,
    }


def compute_isotropy(embeddings: np.ndarray, seed: int = SEED,
                      n_sample: int = 3000, tax_arrays: Optional[Dict] = None) -> dict:
    """
    Isotropy analysis: global cosine similarity, participation ratio, local cosine.
    """
    rng = np.random.default_rng(seed)
    N = len(embeddings)
    n = min(N, n_sample)
    idx = rng.choice(N, size=n, replace=False)
    iso_emb = embeddings[idx]

    # Global average cosine similarity (upper triangle)
    global_sim = iso_emb @ iso_emb.T
    triu = np.triu_indices(n, k=1)
    global_avg_sim = float(np.mean(global_sim[triu]))
    global_std_sim = float(np.std(global_sim[triu]))

    # Participation ratio from eigenvalue spectrum
    cov = np.cov(iso_emb.T)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = eigenvalues[eigenvalues > 0]
    eigenvalues = np.sort(eigenvalues)[::-1]
    participation_ratio = float((np.sum(eigenvalues)) ** 2 / np.sum(eigenvalues ** 2))

    # Local isotropy: within-species cosine similarity
    local_avg_sim = float('nan')
    if tax_arrays is not None:
        species_sub = tax_arrays['species'][idx]
        unique_sp = sorted(set(species_sub))
        sp_to_local_idx = {sp: np.where(species_sub == sp)[0] for sp in unique_sp}

        local_sims = []
        for sp in list(sp_to_local_idx.keys())[:50]:
            idxs_local = sp_to_local_idx[sp]
            if len(idxs_local) >= 3:
                sp_emb = iso_emb[idxs_local]
                sp_sim = sp_emb @ sp_emb.T
                sp_triu = np.triu_indices(len(idxs_local), k=1)
                local_sims.append(float(np.mean(sp_sim[sp_triu])))

        if local_sims:
            local_avg_sim = float(np.mean(local_sims))

    return {
        "global_avg_cosine_sim": global_avg_sim,
        "global_std_cosine_sim": global_std_sim,
        "local_avg_cosine_sim": local_avg_sim,
        "participation_ratio": participation_ratio,
        "n_dims": len(eigenvalues),
        "n_samples": n,
    }


def run_fast_metrics(backbone_key: str) -> dict:
    """Run all fast metrics for a backbone. Returns combined results dict."""
    cfg = BACKBONES[backbone_key]
    label = cfg["label"]
    t0 = time.time()

    logger.info(f"{'=' * 70}")
    logger.info(f"FAST METRICS: {label}")
    logger.info(f"{'=' * 70}")

    # Load embeddings
    logger.info(f"Loading embeddings from {cfg['emb_file']}...")
    t_load = time.time()
    embeddings = np.load(str(cfg["emb_file"]))
    logger.info(f"  Shape: {embeddings.shape}, dtype: {embeddings.dtype} ({time.time()-t_load:.1f}s)")

    # Ensure L2-normalized (should already be, but verify)
    norms = np.linalg.norm(embeddings, axis=1)
    if np.abs(norms.mean() - 1.0) > 0.01:
        logger.warning(f"  Embeddings NOT L2-normalized (mean norm={norms.mean():.4f}), normalizing...")
        embeddings = embeddings / (norms[:, None] + 1e-8)
    else:
        logger.info(f"  L2 norms OK (mean={norms.mean():.6f}, std={norms.std():.6f})")

    # Load taxonomy
    logger.info("Building taxonomy arrays...")
    paths = load_paths_json(cfg["paths_json"])
    lookup = build_taxonomy_lookup()
    tax_arrays = build_taxonomy_arrays(paths, lookup)
    logger.info(f"  {len(paths)} images, {len(set(tax_arrays['species']))} species")

    # Compute species centroids
    logger.info("Computing species centroids...")
    t_c = time.time()
    centroids, centroid_species = compute_species_centroids(embeddings, tax_arrays['species'])
    logger.info(f"  {len(centroid_species)} centroids ({time.time()-t_c:.1f}s)")

    results = {
        "backbone": label,
        "backbone_key": backbone_key,
        "mode": "fast",
        "n_images": len(embeddings),
        "embedding_dim": int(embeddings.shape[1]),
        "n_species_centroids": len(centroid_species),
        "seed": SEED,
    }

    # 1. RankMe
    logger.info("\n  [1/7] RankMe...")
    t1 = time.time()
    results["rankme"] = compute_rankme(embeddings, seed=SEED)
    logger.info(f"    RankMe = {results['rankme']['rankme']:.1f} / {results['rankme']['embedding_dim']} "
                f"({results['rankme']['rankme_pct']:.1f}%) [{time.time()-t1:.1f}s]")

    # 2. Triplet Accuracy
    logger.info("\n  [2/7] Triplet Accuracy (50K triplets)...")
    t1 = time.time()
    results["triplet_accuracy"] = compute_triplet_accuracy(embeddings, tax_arrays, seed=SEED)
    for k, v in results["triplet_accuracy"].items():
        logger.info(f"    {k}: {v:.4f}")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    # 3. Discriminability
    logger.info("\n  [3/7] Per-level Discriminability...")
    t1 = time.time()
    results["discriminability"] = compute_discriminability(centroids, centroid_species, lookup, seed=SEED)
    for k, v in results["discriminability"].items():
        logger.info(f"    {k}: disc={v['discriminability']:+.4f}, ratio={v['separation_ratio']:.2f}x")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    # 4. CPCC
    logger.info("\n  [4/7] Cophenetic Correlation (CPCC)...")
    t1 = time.time()
    results["cpcc"] = compute_cpcc(centroids, centroid_species, lookup)
    for k, v in results["cpcc"].items():
        logger.info(f"    {k}: {v:.4f}")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    # 5. Alignment & Uniformity
    logger.info("\n  [5/7] Alignment & Uniformity...")
    t1 = time.time()
    results["alignment_uniformity"] = compute_alignment_uniformity(embeddings, tax_arrays, seed=SEED)
    logger.info(f"    Alignment = {results['alignment_uniformity']['alignment']:.4f}")
    logger.info(f"    Uniformity = {results['alignment_uniformity']['uniformity']:.4f}")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    # 6. Hubness
    logger.info("\n  [6/7] Hubness Analysis...")
    t1 = time.time()
    results["hubness"] = compute_hubness(embeddings, seed=SEED)
    logger.info(f"    Skewness = {results['hubness']['skewness']:.4f}")
    logger.info(f"    Hubs = {results['hubness']['n_hubs']} ({results['hubness']['hub_pct']:.1f}%)")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    # 7. Isotropy
    logger.info("\n  [7/7] Isotropy Analysis...")
    t1 = time.time()
    results["isotropy"] = compute_isotropy(embeddings, seed=SEED, tax_arrays=tax_arrays)
    logger.info(f"    Global avg cos sim = {results['isotropy']['global_avg_cosine_sim']:.4f}")
    logger.info(f"    Participation Ratio = {results['isotropy']['participation_ratio']:.1f}")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    results["total_time_s"] = time.time() - t0
    logger.info(f"\n  FAST TOTAL: {results['total_time_s']:.1f}s")

    return results


# =============================================================================
# SLOW METRICS (require FAISS kNN)
# =============================================================================

def compute_faiss_knn(embeddings: np.ndarray, k: int = 21,
                      batch_size: int = 50000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact kNN using FAISS IndexFlatIP on L2-normalized embeddings.
    Returns (idx_all, sims_all) of shape (N, k).
    """
    import faiss

    N, dim = embeddings.shape
    logger.info(f"  FAISS kNN: {N} vectors, dim={dim}, k={k}")

    faiss.omp_set_num_threads(64)
    logger.info(f"  FAISS threads: {faiss.omp_get_max_threads()}")

    emb_f32 = np.ascontiguousarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(dim)
    index.add(emb_f32)
    logger.info(f"  Index built: {index.ntotal} vectors")

    sims_all = np.empty((N, k), dtype=np.float32)
    idx_all = np.empty((N, k), dtype=np.int64)

    t0 = time.time()
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        query_batch = np.ascontiguousarray(emb_f32[start:end])
        sims_batch, idx_batch = index.search(query_batch, k)
        sims_all[start:end] = sims_batch
        idx_all[start:end] = idx_batch
        elapsed = time.time() - t0
        rate = end / elapsed if elapsed > 0 else 0
        eta = (N - end) / rate if rate > 0 else 0
        logger.info(f"  FAISS kNN: {end}/{N} ({end/N*100:.1f}%) [{elapsed:.0f}s, ETA {eta:.0f}s]")

    return idx_all, sims_all


def load_or_compute_knn(backbone_key: str, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Load kNN from cache or compute with FAISS. Always validates self-match."""
    cfg = BACKBONES[backbone_key]
    label = cfg["label"]
    k = 21

    # Check for existing cache in backbone's own directory
    if cfg["knn_cache_idx"] is not None and Path(cfg["knn_cache_idx"]).exists():
        logger.info(f"  Loading kNN cache from {cfg['knn_cache_idx']}")
        idx_all = np.load(str(cfg["knn_cache_idx"]))
        sims_all = np.load(str(cfg["knn_cache_sims"]))
        logger.info(f"  Loaded: idx={idx_all.shape}, sims={sims_all.shape}")
    else:
        # Check our own output cache
        cached_idx = KNN_CACHE_DIR / f"{label}_knn_idx_k{k}.npy"
        cached_sims = KNN_CACHE_DIR / f"{label}_knn_sims_k{k}.npy"

        if cached_idx.exists() and cached_sims.exists():
            logger.info(f"  Loading kNN from output cache: {cached_idx}")
            idx_all = np.load(str(cached_idx))
            sims_all = np.load(str(cached_sims))
            logger.info(f"  Loaded: idx={idx_all.shape}, sims={sims_all.shape}")
        else:
            logger.info(f"  No kNN cache for {label} — computing with FAISS...")
            t0 = time.time()
            idx_all, sims_all = compute_faiss_knn(embeddings, k=k)
            elapsed = time.time() - t0
            logger.info(f"  FAISS complete: {elapsed:.1f}s ({elapsed/3600:.2f}h)")

            # Save to output cache
            KNN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(str(cached_idx), idx_all)
            np.save(str(cached_sims), sims_all)
            logger.info(f"  Saved kNN cache: {cached_idx.name}, {cached_sims.name}")

    # CRITICAL: Validate self-match
    self_first = np.mean(idx_all[:, 0] == np.arange(len(idx_all))) * 100
    logger.info(f"  Self-match rate: {self_first:.2f}%")
    assert self_first > 99.0, f"kNN self-match FAILED: {self_first:.2f}% (expected >99%)"

    return idx_all, sims_all


def compute_knn_accuracy(idx_all: np.ndarray, tax_arrays: Dict[str, np.ndarray]) -> dict:
    """
    kNN@1/@5 accuracy at species/genus/family/order levels.
    Also computes error taxonomic distance distribution.
    """
    N = len(idx_all)
    species_arr = tax_arrays['species']
    genus_arr = tax_arrays['genus']
    family_arr = tax_arrays['family']
    order_arr = tax_arrays['order']

    results = {}

    for k_val in [1, 5]:
        # For each query, check if ANY of its k neighbors match at each level
        # (excluding self, which is always position 0)
        neighbors = idx_all[:, 1:k_val + 1]  # (N, k_val)

        for level_name, labels in [("species", species_arr), ("genus", genus_arr),
                                    ("family", family_arr), ("order", order_arr)]:
            query_labels = labels
            nn_labels = labels[neighbors]  # (N, k_val)

            if k_val == 1:
                correct = np.sum(nn_labels[:, 0] == query_labels)
            else:
                # kNN@5: at least one of the k neighbors matches
                correct = np.sum(np.any(nn_labels == query_labels[:, None], axis=1))

            acc = correct / N * 100
            results[f"knn@{k_val}_{level_name}"] = float(acc)

    # Error taxonomic distance for kNN@1 errors
    nn1 = idx_all[:, 1]  # first non-self neighbor
    nn1_species = species_arr[nn1]
    nn1_genus = genus_arr[nn1]
    nn1_family = family_arr[nn1]
    nn1_order = order_arr[nn1]

    errors = nn1_species != species_arr
    n_errors = np.sum(errors)

    if n_errors > 0:
        # Taxonomic distance: 0=same_sp, 1=same_genus, 2=same_family, 3=same_order, 4=diff_order
        tax_dist = np.full(n_errors, 4, dtype=np.int32)

        err_idx = np.where(errors)[0]
        same_order = order_arr[err_idx] == nn1_order[err_idx]
        tax_dist[same_order] = 3
        same_family = family_arr[err_idx] == nn1_family[err_idx]
        tax_dist[same_family] = 2
        same_genus = genus_arr[err_idx] == nn1_genus[err_idx]
        tax_dist[same_genus] = 1

        results["error_tax_dist_mean"] = float(np.mean(tax_dist))
        results["error_pct_same_genus"] = float(np.mean(tax_dist == 1) * 100)
        results["error_pct_same_family"] = float(np.mean(tax_dist == 2) * 100)
        results["error_pct_same_order"] = float(np.mean(tax_dist == 3) * 100)
        results["error_pct_diff_order"] = float(np.mean(tax_dist == 4) * 100)
        results["n_errors"] = int(n_errors)

    return results


def taxonomy_relevance_score(q_sp, q_gen, q_fam, q_ord,
                              n_sp, n_gen, n_fam, n_ord) -> float:
    """Graded relevance based on taxonomic proximity."""
    if q_sp == n_sp:
        return 3.0
    if q_gen == n_gen:
        return 2.0
    if q_fam == n_fam:
        return 1.0
    if q_ord == n_ord:
        return 0.5
    return 0.0


def ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    """Compute NDCG@K from relevance scores sorted by model ranking."""
    relevances = np.array(relevances[:k], dtype=np.float64)
    if relevances.sum() == 0:
        return 0.0
    dcg = np.sum(relevances / np.log2(np.arange(2, len(relevances) + 2)))
    ideal = np.sort(relevances)[::-1]
    idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2)))
    return float(dcg / (idcg + 1e-10))


def compute_hier_ndcg(idx_all: np.ndarray, tax_arrays: Dict[str, np.ndarray],
                       seed: int = SEED, n_queries: int = 2000) -> dict:
    """Hierarchical NDCG with graded taxonomic relevance."""
    rng = np.random.default_rng(seed)
    N = len(idx_all)
    query_indices = rng.choice(N, size=min(N, n_queries), replace=False)

    sp_arr = tax_arrays['species']
    gen_arr = tax_arrays['genus']
    fam_arr = tax_arrays['family']
    ord_arr = tax_arrays['order']

    K_vals = [1, 5, 10, 20]
    ndcg_scores = {k: [] for k in K_vals}

    for qi in query_indices:
        q_sp, q_gen, q_fam, q_ord = sp_arr[qi], gen_arr[qi], fam_arr[qi], ord_arr[qi]

        neighbors = idx_all[qi]
        # Skip self-match
        start = 1 if neighbors[0] == qi else 0
        ranked = neighbors[start:start + max(K_vals)]

        relevances = []
        for r in ranked:
            relevances.append(taxonomy_relevance_score(
                q_sp, q_gen, q_fam, q_ord,
                sp_arr[r], gen_arr[r], fam_arr[r], ord_arr[r]
            ))

        for k in K_vals:
            ndcg_scores[k].append(ndcg_at_k(relevances, k))

    results = {}
    for k in K_vals:
        results[f"ndcg@{k}"] = float(np.mean(ndcg_scores[k]))

    return results


def average_precision_at_k(ranked_relevant: np.ndarray, k: int, n_total_relevant: int) -> float:
    """Compute AP@K given boolean array of relevance in ranked order."""
    ranked_relevant = np.array(ranked_relevant[:k], dtype=bool)
    if not ranked_relevant.any():
        return 0.0
    precisions = np.cumsum(ranked_relevant).astype(float) / np.arange(1, len(ranked_relevant) + 1)
    return float(np.sum(precisions * ranked_relevant) / min(n_total_relevant, k))


def compute_map_at_k(idx_all: np.ndarray, tax_arrays: Dict[str, np.ndarray],
                      seed: int = SEED, n_queries: int = 5000) -> dict:
    """Mean Average Precision (binary species relevance)."""
    rng = np.random.default_rng(seed)
    N = len(idx_all)
    query_indices = rng.choice(N, size=min(N, n_queries), replace=False)

    sp_arr = tax_arrays['species']
    sp_unique, sp_counts = np.unique(sp_arr, return_counts=True)
    sp_to_count = dict(zip(sp_unique, sp_counts))

    K_vals = [1, 5, 10, 20]
    map_scores = {k: [] for k in K_vals}

    for qi in query_indices:
        query_sp = sp_arr[qi]
        self_first = (idx_all[qi, 0] == qi)
        if self_first:
            nn_idx = idx_all[qi, 1:21]
        else:
            nn_idx = idx_all[qi, :20]

        nn_species = sp_arr[nn_idx]
        ranked_relevant = (nn_species == query_sp)
        n_total_rel = sp_to_count.get(query_sp, 1) - 1  # exclude self

        for k in K_vals:
            map_scores[k].append(average_precision_at_k(ranked_relevant, k, n_total_rel))

    results = {}
    for k in K_vals:
        results[f"map@{k}"] = float(np.mean(map_scores[k]))

    return results


def run_slow_metrics(backbone_key: str) -> dict:
    """Run all slow (kNN-dependent) metrics for a backbone."""
    cfg = BACKBONES[backbone_key]
    label = cfg["label"]
    t0 = time.time()

    logger.info(f"{'=' * 70}")
    logger.info(f"SLOW METRICS: {label}")
    logger.info(f"{'=' * 70}")

    # Load embeddings
    logger.info(f"Loading embeddings from {cfg['emb_file']}...")
    embeddings = np.load(str(cfg["emb_file"]))
    logger.info(f"  Shape: {embeddings.shape}")

    # Ensure L2-normalized
    norms = np.linalg.norm(embeddings, axis=1)
    if np.abs(norms.mean() - 1.0) > 0.01:
        logger.warning(f"  Normalizing embeddings...")
        embeddings = embeddings / (norms[:, None] + 1e-8)

    # Load taxonomy
    paths = load_paths_json(cfg["paths_json"])
    lookup = build_taxonomy_lookup()
    tax_arrays = build_taxonomy_arrays(paths, lookup)

    results = {
        "backbone": label,
        "backbone_key": backbone_key,
        "mode": "slow",
        "n_images": len(embeddings),
        "embedding_dim": int(embeddings.shape[1]),
        "seed": SEED,
    }

    # Load or compute kNN
    logger.info("\n  [1/3] kNN (FAISS IndexFlatIP, k=21)...")
    t1 = time.time()
    idx_all, sims_all = load_or_compute_knn(backbone_key, embeddings)
    logger.info(f"    kNN ready [{time.time()-t1:.1f}s]")

    # kNN accuracy
    logger.info("\n  [2/3] kNN Accuracy @ 1,5 × species/genus/family/order...")
    t1 = time.time()
    results["knn_accuracy"] = compute_knn_accuracy(idx_all, tax_arrays)
    for k, v in sorted(results["knn_accuracy"].items()):
        if "knn@" in k:
            logger.info(f"    {k}: {v:.2f}%")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    # Hierarchical NDCG
    logger.info("\n  [3a/3] Hierarchical NDCG (2000 queries)...")
    t1 = time.time()
    results["hier_ndcg"] = compute_hier_ndcg(idx_all, tax_arrays, seed=SEED)
    for k, v in results["hier_ndcg"].items():
        logger.info(f"    {k}: {v:.4f}")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    # MAP@K
    logger.info("\n  [3b/3] MAP@K (5000 queries)...")
    t1 = time.time()
    results["map"] = compute_map_at_k(idx_all, tax_arrays, seed=SEED)
    for k, v in results["map"].items():
        logger.info(f"    {k}: {v:.4f}")
    logger.info(f"    [{time.time()-t1:.1f}s]")

    results["total_time_s"] = time.time() - t0
    logger.info(f"\n  SLOW TOTAL: {results['total_time_s']:.1f}s")

    return results


# =============================================================================
# MERGE MODE
# =============================================================================

def flatten_results(results: dict) -> dict:
    """Flatten nested metric dicts into a single-level dict for CSV."""
    flat = {}
    for key, val in results.items():
        if isinstance(val, dict):
            for sub_key, sub_val in val.items():
                if isinstance(sub_val, dict):
                    for sub_sub_key, sub_sub_val in sub_val.items():
                        flat[f"{key}_{sub_key}_{sub_sub_key}"] = sub_sub_val
                else:
                    flat[f"{key}_{sub_key}"] = sub_val
        else:
            flat[key] = val
    return flat


def run_merge():
    """Merge fast+slow JSONs → comparison CSV + markdown report."""
    logger.info("=" * 70)
    logger.info("MERGE MODE: Combining results")
    logger.info("=" * 70)

    # Load all JSON results
    all_data = {}
    for backbone_key, cfg in BACKBONES.items():
        label = cfg["label"]
        all_data[label] = {}

        for mode in ["fast", "slow"]:
            json_path = OUTPUT_DIR / f"{label}_{mode}_metrics.json"
            if json_path.exists():
                with open(json_path) as f:
                    all_data[label][mode] = json.load(f)
                logger.info(f"  Loaded: {json_path.name}")
            else:
                logger.warning(f"  MISSING: {json_path.name}")

    # Flatten and merge per backbone
    merged_rows = []
    for label in ["DINOv3-7B", "DINOv2-g"]:
        combined = {"backbone": label}
        for mode in ["fast", "slow"]:
            if mode in all_data.get(label, {}):
                data = all_data[label][mode]
                flat = flatten_results(data)
                combined.update(flat)
        merged_rows.append(combined)

    # Write CSV
    if merged_rows:
        csv_path = OUTPUT_DIR / "embedding_quality_comparison.csv"
        fieldnames = list(merged_rows[0].keys())
        # Ensure both rows have same keys
        all_keys = set()
        for row in merged_rows:
            all_keys.update(row.keys())
        fieldnames = sorted(all_keys)

        with open(str(csv_path), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            for row in merged_rows:
                writer.writerow(row)
        logger.info(f"  CSV written: {csv_path}")

    # Generate report
    generate_report(all_data)


def _fmt(v, decimals=4):
    """Format a value for the report."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if isinstance(v, float):
        if abs(v) > 100:
            return f"{v:.1f}"
        return f"{v:.{decimals}f}"
    return str(v)


def generate_report(all_data: dict):
    """Generate markdown comparison report."""
    lines = []
    lines.append("# Embedding Quality: DINOv3-7B vs DINOv2-g/14")
    lines.append("**Purpose:** Clustering-independent metrics explaining WHY DINOv3-7B produces better clusters")
    lines.append("")
    lines.append("## Setup")
    lines.append("- **DINOv3-7B**: 4096-dim CLS, 512px, L2-normalized")
    lines.append("- **DINOv2-g/14**: 1536-dim CLS, 518px, L2-normalized")
    lines.append("- Same dataset (391,374 images), same taxonomy, same random seed (42)")
    lines.append("- All metrics computed on each backbone's OWN embedding space")
    lines.append("")

    d3 = all_data.get("DINOv3-7B", {})
    d2 = all_data.get("DINOv2-g", {})

    # --- Fast metrics ---
    d3f = d3.get("fast", {})
    d2f = d2.get("fast", {})

    if d3f and d2f:
        lines.append("## Representation Quality (Fast Metrics)")
        lines.append("")

        # RankMe
        lines.append("### RankMe (Effective Rank)")
        lines.append("")
        lines.append("| Metric | DINOv3-7B | DINOv2-g | Winner |")
        lines.append("|--------|-----------|----------|--------|")
        v3_rm = d3f.get("rankme", {}).get("rankme", 0)
        v2_rm = d2f.get("rankme", {}).get("rankme", 0)
        winner = "DINOv3-7B" if v3_rm > v2_rm else "DINOv2-g"
        lines.append(f"| RankMe | {_fmt(v3_rm, 1)} / {d3f.get('rankme',{}).get('embedding_dim',0)} "
                     f"| {_fmt(v2_rm, 1)} / {d2f.get('rankme',{}).get('embedding_dim',0)} | {winner} |")
        v3_pct = d3f.get("rankme", {}).get("rankme_pct", 0)
        v2_pct = d2f.get("rankme", {}).get("rankme_pct", 0)
        lines.append(f"| RankMe % | {_fmt(v3_pct, 1)}% | {_fmt(v2_pct, 1)}% | {('DINOv3-7B' if v3_pct > v2_pct else 'DINOv2-g')} |")
        lines.append("")

        # Triplet Accuracy
        lines.append("### Triplet Accuracy (50K triplets)")
        lines.append("")
        lines.append("| Level | DINOv3-7B | DINOv2-g | Delta | Winner |")
        lines.append("|-------|-----------|----------|-------|--------|")
        for level in ["species_same_genus_vs_diff", "genus_same_family_vs_diff", "family_same_order_vs_diff"]:
            v3_v = d3f.get("triplet_accuracy", {}).get(level, 0)
            v2_v = d2f.get("triplet_accuracy", {}).get(level, 0)
            delta = v3_v - v2_v
            winner = "DINOv3-7B" if delta > 0 else "DINOv2-g"
            short_name = level.replace("_same_", " (").replace("_vs_diff", " vs diff)")
            lines.append(f"| {short_name} | {_fmt(v3_v)} | {_fmt(v2_v)} | {delta:+.4f} | {winner} |")
        lines.append("")

        # Discriminability
        lines.append("### Per-Level Discriminability")
        lines.append("")
        lines.append("| Level | DINOv3-7B | DINOv2-g | Delta | Winner |")
        lines.append("|-------|-----------|----------|-------|--------|")
        for level in ["genus", "family", "order"]:
            v3_d = d3f.get("discriminability", {}).get(level, {}).get("discriminability", 0)
            v2_d = d2f.get("discriminability", {}).get(level, {}).get("discriminability", 0)
            delta = v3_d - v2_d
            winner = "DINOv3-7B" if delta > 0 else "DINOv2-g"
            lines.append(f"| {level.capitalize()} | {_fmt(v3_d)} | {_fmt(v2_d)} | {delta:+.4f} | {winner} |")
        lines.append("")

        # CPCC
        lines.append("### CPCC (Cophenetic Correlation)")
        lines.append("")
        lines.append("| Level | DINOv3-7B | DINOv2-g | Delta | Winner |")
        lines.append("|-------|-----------|----------|-------|--------|")
        for level in ["species_ward", "species_average", "genus_ward", "family_ward"]:
            v3_c = d3f.get("cpcc", {}).get(level, float('nan'))
            v2_c = d2f.get("cpcc", {}).get(level, float('nan'))
            if isinstance(v3_c, float) and not np.isnan(v3_c) and isinstance(v2_c, float) and not np.isnan(v2_c):
                delta = v3_c - v2_c
                winner = "DINOv3-7B" if delta > 0 else "DINOv2-g"
                lines.append(f"| {level} | {_fmt(v3_c)} | {_fmt(v2_c)} | {delta:+.4f} | {winner} |")
        lines.append("")

        # Alignment & Uniformity
        lines.append("### Alignment & Uniformity (Wang & Isola 2020)")
        lines.append("")
        lines.append("| Metric | DINOv3-7B | DINOv2-g | Winner |")
        lines.append("|--------|-----------|----------|--------|")
        v3_a = d3f.get("alignment_uniformity", {}).get("alignment", 0)
        v2_a = d2f.get("alignment_uniformity", {}).get("alignment", 0)
        lines.append(f"| Alignment (lower=better) | {_fmt(v3_a)} | {_fmt(v2_a)} | {'DINOv3-7B' if v3_a < v2_a else 'DINOv2-g'} |")
        v3_u = d3f.get("alignment_uniformity", {}).get("uniformity", 0)
        v2_u = d2f.get("alignment_uniformity", {}).get("uniformity", 0)
        lines.append(f"| Uniformity (lower=better) | {_fmt(v3_u)} | {_fmt(v2_u)} | {'DINOv3-7B' if v3_u < v2_u else 'DINOv2-g'} |")
        lines.append("")

        # Hubness
        lines.append("### Hubness (k-Occurrence Skewness)")
        lines.append("")
        lines.append("| Metric | DINOv3-7B | DINOv2-g | Winner |")
        lines.append("|--------|-----------|----------|--------|")
        v3_h = d3f.get("hubness", {}).get("skewness", 0)
        v2_h = d2f.get("hubness", {}).get("skewness", 0)
        lines.append(f"| Skewness (lower=better) | {_fmt(v3_h)} | {_fmt(v2_h)} | {'DINOv3-7B' if v3_h < v2_h else 'DINOv2-g'} |")
        lines.append("")

        # Isotropy
        lines.append("### Isotropy")
        lines.append("")
        lines.append("| Metric | DINOv3-7B | DINOv2-g | Winner |")
        lines.append("|--------|-----------|----------|--------|")
        v3_g = d3f.get("isotropy", {}).get("global_avg_cosine_sim", 0)
        v2_g = d2f.get("isotropy", {}).get("global_avg_cosine_sim", 0)
        lines.append(f"| Global avg cos (lower=more isotropic) | {_fmt(v3_g)} | {_fmt(v2_g)} | {'DINOv3-7B' if v3_g < v2_g else 'DINOv2-g'} |")
        v3_pr = d3f.get("isotropy", {}).get("participation_ratio", 0)
        v2_pr = d2f.get("isotropy", {}).get("participation_ratio", 0)
        lines.append(f"| Participation Ratio (higher=better) | {_fmt(v3_pr, 1)} | {_fmt(v2_pr, 1)} | {'DINOv3-7B' if v3_pr > v2_pr else 'DINOv2-g'} |")
        lines.append("")

    # --- Slow metrics ---
    d3s = d3.get("slow", {})
    d2s = d2.get("slow", {})

    if d3s and d2s:
        lines.append("## Retrieval Quality (Slow Metrics — Full kNN)")
        lines.append("")

        # kNN accuracy
        lines.append("### kNN Accuracy")
        lines.append("")
        lines.append("| Metric | DINOv3-7B | DINOv2-g | Delta | Winner |")
        lines.append("|--------|-----------|----------|-------|--------|")
        for metric in ["knn@1_species", "knn@1_genus", "knn@1_family", "knn@1_order",
                       "knn@5_species", "knn@5_genus", "knn@5_family", "knn@5_order"]:
            v3_v = d3s.get("knn_accuracy", {}).get(metric, 0)
            v2_v = d2s.get("knn_accuracy", {}).get(metric, 0)
            delta = v3_v - v2_v
            winner = "DINOv3-7B" if delta > 0 else "DINOv2-g"
            lines.append(f"| {metric} | {_fmt(v3_v, 2)}% | {_fmt(v2_v, 2)}% | {delta:+.2f}pp | {winner} |")

        # Error distance
        v3_ed = d3s.get("knn_accuracy", {}).get("error_tax_dist_mean", 0)
        v2_ed = d2s.get("knn_accuracy", {}).get("error_tax_dist_mean", 0)
        lines.append(f"| Error tax dist (lower=better) | {_fmt(v3_ed, 2)} | {_fmt(v2_ed, 2)} | {v3_ed-v2_ed:+.2f} | {'DINOv3-7B' if v3_ed < v2_ed else 'DINOv2-g'} |")
        lines.append("")

        # NDCG
        lines.append("### Hierarchical NDCG (Taxonomy-Graded Retrieval)")
        lines.append("")
        lines.append("| K | DINOv3-7B | DINOv2-g | Delta | Winner |")
        lines.append("|---|-----------|----------|-------|--------|")
        for k in [1, 5, 10, 20]:
            v3_v = d3s.get("hier_ndcg", {}).get(f"ndcg@{k}", 0)
            v2_v = d2s.get("hier_ndcg", {}).get(f"ndcg@{k}", 0)
            delta = v3_v - v2_v
            winner = "DINOv3-7B" if delta > 0 else "DINOv2-g"
            lines.append(f"| NDCG@{k} | {_fmt(v3_v)} | {_fmt(v2_v)} | {delta:+.4f} | {winner} |")
        lines.append("")

        # MAP
        lines.append("### MAP@K (Mean Average Precision)")
        lines.append("")
        lines.append("| K | DINOv3-7B | DINOv2-g | Delta | Winner |")
        lines.append("|---|-----------|----------|-------|--------|")
        for k in [1, 5, 10, 20]:
            v3_v = d3s.get("map", {}).get(f"map@{k}", 0)
            v2_v = d2s.get("map", {}).get(f"map@{k}", 0)
            delta = v3_v - v2_v
            winner = "DINOv3-7B" if delta > 0 else "DINOv2-g"
            lines.append(f"| MAP@{k} | {_fmt(v3_v)} | {_fmt(v2_v)} | {delta:+.4f} | {winner} |")
        lines.append("")

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(str(REPORT_FILE), 'w') as f:
        f.write('\n'.join(lines))
    logger.info(f"  Report written: {REPORT_FILE}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Embedding Quality Metrics V1")
    parser.add_argument("--mode", required=True, choices=["fast", "slow", "merge"],
                       help="Execution mode: fast (no kNN), slow (FAISS kNN), merge (combine)")
    parser.add_argument("--backbone", choices=["dinov3", "dinov2g"],
                       help="Backbone to evaluate (required for fast/slow modes)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )

    np.random.seed(args.seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "merge":
        run_merge()
        return

    if args.backbone is None:
        parser.error("--backbone is required for fast/slow modes")

    cfg = BACKBONES[args.backbone]
    label = cfg["label"]

    if args.mode == "fast":
        results = run_fast_metrics(args.backbone)
    elif args.mode == "slow":
        results = run_slow_metrics(args.backbone)

    # Save JSON
    out_file = OUTPUT_DIR / f"{label}_{args.mode}_metrics.json"
    with open(str(out_file), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Saved: {out_file}")

    logger.info("DONE")


if __name__ == "__main__":
    main()
