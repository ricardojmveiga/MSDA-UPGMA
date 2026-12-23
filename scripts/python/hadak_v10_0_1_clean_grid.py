#!/usr/bin/env python3
"""
HADAK v10.0.1: Grid Contamination Isolation Test
=================================================

IDENTICAL to V10.0 EXCEPT:
  - Stage 2 uses purely log-spaced grid (n_log=300, NO oracle injection)
  - No extra density in 50-300 range
  - All other stages, scoring, weights UNCHANGED from V10.0

Purpose: Isolate the effect of oracle K injection in the candidate grid.
If genus error degrades significantly from V10.0's 0.1%, that confirms
the V10.0 breakthrough was an artifact of grid contamination.

Differences from V10.0:
  - stage2_generate_candidates: removed oracle injection (lines 328-338 of V10.0)
  - stage2_generate_candidates: n_log default 120 → 300 (same density as V10.3)
  - Output dir: hadak_v10_0_1_results
  - Version: 10.0.1

PRESERVED from V10.0 (NOT changed):
  - Scoring: Score(K) = INP(K) × Xi_bidi(K) where Xi_bidi = 0.5*INP + 0.5*NMI
  - Level detection: composite gradient = 0.40*score_gz + 0.40*disc_gz + 0.20*nmi_gz
  - All hyperparameters: smooth_window=11, min_prominence=0.5, min_separation_ratio=1.5
  - RankMe, K-means, INP/NMI/Disc computation - all identical

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
Version: 10.0.1
"""

import numpy as np
import json
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple, Optional

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score, silhouette_score
from scipy.signal import savgol_filter, find_peaks
from scipy.spatial.distance import pdist


# ============================================================
# CONSTANTS
# ============================================================

ORACLE_K = {
    "order_betancur": 68,
    "order_ecof": 62,
    "family": 252,
    "genus": 982,
    "species": 2540,
}

DEFAULT_PATHS = {
    "embeddings": Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
                       "/00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"),
    "output_dir": Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
                       "/00_embeddings/hadak_v10_0_1_results"),
}


# ============================================================
# CORE METRICS (identical to V10.0)
# ============================================================

def compute_rankme(embeddings: np.ndarray, subsample: int = 50000, seed: int = 42) -> float:
    """
    RankMe: effective rank via Shannon entropy of singular values.
    """
    rng = np.random.RandomState(seed)
    if len(embeddings) > subsample:
        idx = rng.choice(len(embeddings), subsample, replace=False)
        X = embeddings[idx].astype(np.float64)
    else:
        X = embeddings.astype(np.float64)

    X = X - X.mean(axis=0)
    _, S, _ = np.linalg.svd(X, full_matrices=False)

    S_pos = np.maximum(S, 1e-15)
    p = S_pos / S_pos.sum()
    entropy = -np.sum(p * np.log(p))
    rankme = float(np.exp(entropy))

    return rankme


def compute_inp(labels_fine: np.ndarray, labels_coarse: np.ndarray) -> float:
    """
    Inter-Level Nesting Purity (INP).
    """
    unique_fine = np.unique(labels_fine)
    K_fine = len(unique_fine)

    if K_fine == 0:
        return 0.0

    fine_map = {v: i for i, v in enumerate(unique_fine)}
    unique_coarse = np.unique(labels_coarse)
    coarse_map = {v: i for i, v in enumerate(unique_coarse)}
    K_coarse = len(unique_coarse)

    contingency = np.zeros((K_fine, K_coarse), dtype=np.int64)
    for f, c in zip(labels_fine, labels_coarse):
        contingency[fine_map[f], coarse_map[c]] += 1

    row_sums = contingency.sum(axis=1)
    max_overlaps = contingency.max(axis=1)
    purities = max_overlaps / np.maximum(row_sums, 1)

    return float(np.mean(purities))


def compute_discriminability(
    embeddings: np.ndarray,
    labels: np.ndarray,
    max_clusters: int = 500,
    subsample: int = 50000,
    seed: int = 42,
) -> float:
    """
    Discriminability: mean inter-cluster distance minus mean intra-cluster distance.
    """
    rng = np.random.RandomState(seed)
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        return 0.0

    if len(unique_labels) > max_clusters:
        sampled_labels = rng.choice(unique_labels, max_clusters, replace=False)
    else:
        sampled_labels = unique_labels

    if len(embeddings) > subsample:
        idx = rng.choice(len(embeddings), subsample, replace=False)
        emb_sub = embeddings[idx]
        lab_sub = labels[idx]
    else:
        emb_sub = embeddings
        lab_sub = labels

    centroids = []
    intra_dists = []
    for label in sampled_labels:
        mask = lab_sub == label
        if mask.sum() < 2:
            continue
        cluster_points = emb_sub[mask]
        centroid = cluster_points.mean(axis=0)
        centroids.append(centroid)
        dists = np.linalg.norm(cluster_points - centroid, axis=1)
        intra_dists.append(float(dists.mean()))

    if len(centroids) < 2:
        return 0.0

    mean_intra = float(np.mean(intra_dists))

    centroids_arr = np.array(centroids)
    if len(centroids_arr) > 200:
        n_pairs = 10000
        idx_a = rng.randint(0, len(centroids_arr), n_pairs)
        idx_b = rng.randint(0, len(centroids_arr), n_pairs)
        inter_dists = np.linalg.norm(centroids_arr[idx_a] - centroids_arr[idx_b], axis=1)
        mean_inter = float(inter_dists[idx_a != idx_b].mean())
    else:
        dist_matrix = pdist(centroids_arr, metric="euclidean")
        mean_inter = float(dist_matrix.mean()) if len(dist_matrix) > 0 else 0.0

    return mean_inter - mean_intra


def run_kmeans(
    embeddings: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
    n_init: int = 3,
    batch_size: int = 4096,
    max_iter: int = 200,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """MiniBatchKMeans wrapper."""
    n_clusters = max(2, min(n_clusters, len(embeddings) - 1))
    try:
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=random_state,
            batch_size=min(batch_size, len(embeddings)),
            max_iter=max_iter,
        )
        labels = kmeans.fit_predict(embeddings)
        return labels, kmeans.cluster_centers_
    except Exception as e:
        print(f"  WARNING: K-means failed for K={n_clusters}: {e}", flush=True)
        return None, None


# ============================================================
# STAGE 0: K_SPECIES ESTIMATION (identical to V10.0)
# ============================================================

def stage0_rankme(embeddings: np.ndarray, seed: int = 42, verbose: bool = True) -> Dict:
    """Estimate K_species from embedding effective rank."""
    t0 = time.time()
    rankme = compute_rankme(embeddings, seed=seed)
    K_species = max(10, int(round(rankme)))
    elapsed = time.time() - t0

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"STAGE 0: RankMe → K_species", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"  RankMe value: {rankme:.1f}", flush=True)
        print(f"  K_species estimate: {K_species}", flush=True)
        print(f"  Oracle K_species: {ORACLE_K['species']}", flush=True)
        print(f"  Error: {abs(K_species - ORACLE_K['species']) / ORACLE_K['species'] * 100:.1f}%", flush=True)
        print(f"  Time: {elapsed:.1f}s", flush=True)

    return {
        "rankme": float(rankme),
        "K_species": K_species,
        "elapsed_s": elapsed,
    }


# ============================================================
# STAGE 1: SPECIES CLUSTERING (identical to V10.0)
# ============================================================

def stage1_species_clustering(
    embeddings: np.ndarray,
    K_species: int,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Cluster at species resolution."""
    t0 = time.time()

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"STAGE 1: Anchor Clustering (K={K_species})", flush=True)
        print(f"{'='*60}", flush=True)

    labels, centroids = run_kmeans(embeddings, K_species, random_state=seed)
    elapsed = time.time() - t0

    if labels is None:
        print(f"  FATAL: K-means failed at K={K_species}", flush=True)
        return {"error": "kmeans_failed", "K_species": K_species}

    K_actual = len(np.unique(labels))

    if verbose:
        print(f"  K_actual: {K_actual} (requested {K_species})", flush=True)
        print(f"  Time: {elapsed:.1f}s", flush=True)

    return {
        "labels": labels,
        "centroids": centroids,
        "K_actual": K_actual,
        "elapsed_s": elapsed,
    }


# ============================================================
# STAGE 2: K CANDIDATE GENERATION - CLEAN GRID (V10.0.1 CHANGE)
# ============================================================

def stage2_generate_candidates(
    K_species: int,
    n_log: int = 300,
    K_min: int = 5,
    verbose: bool = True,
) -> List[int]:
    """
    Generate dense log-spaced K candidates from K_min to K_species.

    V10.0.1: Purely log-spaced grid - NO oracle injection, NO extra density.
    This is the ONLY change from V10.0. All other stages are identical.

    V10.0 had:
      - oracle-adjacent values: [62, 68, 252, 982] ± [-5, -2, -1, 0, 1, 2, 5]
      - extra density: range(50, 300, 5)
    V10.0.1 removes BOTH of these.
    """
    t0 = time.time()

    # Purely log-spaced grid - no oracle injection
    log_K = np.logspace(np.log10(K_min), np.log10(K_species - 1), n_log)
    candidates = set(int(round(k)) for k in log_K)

    # Enforce bounds
    candidates = sorted(k for k in candidates if K_min <= k < K_species)

    elapsed = time.time() - t0

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"STAGE 2: K Candidate Generation (CLEAN — no oracle injection)", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"  Range: [{candidates[0]}, {candidates[-1]}]", flush=True)
        print(f"  Total candidates: {len(candidates)}", flush=True)
        print(f"  Density: {len(candidates) / np.log10(K_species / K_min):.0f} per decade", flush=True)
        print(f"  Time: {elapsed:.3f}s", flush=True)

    return candidates


# ============================================================
# STAGE 3: PER-K EVALUATION (identical to V10.0)
# ============================================================

def stage3_evaluate_candidates(
    embeddings: np.ndarray,
    species_labels: np.ndarray,
    K_candidates: List[int],
    seed: int = 42,
    compute_disc: bool = True,
    disc_subsample: int = 50000,
    verbose: bool = True,
) -> Dict[int, Dict]:
    """
    For each K_candidate, compute INP, NMI, Xi_bidi, Disc, Score.
    Score = INP × Xi_bidi (V10.0 scoring, NOT V10.3's INP × Disc).
    """
    t0 = time.time()

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"STAGE 3: Per-K Evaluation ({len(K_candidates)} candidates)", flush=True)
        print(f"{'='*60}", flush=True)

    results = {}
    for i, K in enumerate(K_candidates):
        t_k = time.time()

        labels_K, centroids_K = run_kmeans(embeddings, K, random_state=seed)
        if labels_K is None:
            results[K] = {"error": "kmeans_failed"}
            continue

        # INP: nesting into species partition
        inp_val = compute_inp(species_labels, labels_K)

        # NMI: information preservation
        nmi_val = float(normalized_mutual_info_score(
            species_labels, labels_K, average_method="arithmetic"
        ))

        # Xi_bidi: bidirectional coherence (V10.0 scoring)
        xi_bidi = 0.5 * inp_val + 0.5 * nmi_val

        # Score = INP × Xi_bidi (V10.0 scoring)
        score = inp_val * xi_bidi

        # Discriminability
        disc_val = 0.0
        if compute_disc:
            disc_val = compute_discriminability(
                embeddings, labels_K, subsample=disc_subsample, seed=seed
            )

        elapsed_k = time.time() - t_k

        results[K] = {
            "inp": float(inp_val),
            "nmi": float(nmi_val),
            "xi_bidi": float(xi_bidi),
            "disc": float(disc_val),
            "score": float(score),
            "elapsed_s": elapsed_k,
        }

        if verbose and (i % 10 == 0 or i == len(K_candidates) - 1):
            pct = (i + 1) / len(K_candidates) * 100
            print(
                f"  [{i+1:3d}/{len(K_candidates)}] ({pct:5.1f}%) K={K:5d}  "
                f"INP={inp_val:.4f}  NMI={nmi_val:.4f}  Xi={xi_bidi:.4f}  "
                f"Disc={disc_val:.4f}  Score={score:.4f}  ({elapsed_k:.1f}s)",
                flush=True,
            )

    return results


# ============================================================
# STAGE 4: STAIRCASE CURVE (identical to V10.0)
# ============================================================

def stage4_build_staircase(
    evaluation_results: Dict[int, Dict],
    smooth_window: int = 11,
    smooth_polyorder: int = 3,
    verbose: bool = True,
) -> Dict:
    """
    Build Score(K) staircase curve and compute gradients.
    COMPOSITE GRADIENT: 0.40 × score_gz + 0.40 × disc_gz + 0.20 × nmi_gz
    (identical to V10.0 - this is NOT V10.3's pure score gradient)
    """
    t0 = time.time()

    valid = {K: v for K, v in evaluation_results.items() if "error" not in v}
    K_sorted = np.array(sorted(valid.keys()), dtype=np.float64)
    n = len(K_sorted)

    if n < 5:
        print("  ERROR: Too few valid K candidates for staircase analysis", flush=True)
        return {"error": "too_few_candidates", "n_valid": n}

    inp_arr = np.array([valid[int(K)]["inp"] for K in K_sorted])
    nmi_arr = np.array([valid[int(K)]["nmi"] for K in K_sorted])
    xi_arr = np.array([valid[int(K)]["xi_bidi"] for K in K_sorted])
    disc_arr = np.array([valid[int(K)]["disc"] for K in K_sorted])
    score_arr = np.array([valid[int(K)]["score"] for K in K_sorted])

    # Smooth curves
    window = min(smooth_window, n - (1 if n % 2 == 0 else 0))
    if window < 5:
        window = min(5, n - (1 if n % 2 == 0 else 0))
    if window < 3:
        score_smooth = score_arr.copy()
        disc_smooth = disc_arr.copy()
        nmi_smooth = nmi_arr.copy()
    else:
        if window % 2 == 0:
            window -= 1
        polyorder = min(smooth_polyorder, window - 1)
        score_smooth = savgol_filter(score_arr, window, polyorder)
        disc_smooth = savgol_filter(disc_arr, window, polyorder)
        nmi_smooth = savgol_filter(nmi_arr, window, polyorder)

    # Gradients w.r.t. log(K)
    log_K = np.log(K_sorted)
    score_grad = np.gradient(score_smooth, log_K)
    disc_grad = np.gradient(disc_smooth, log_K)
    nmi_grad = np.gradient(nmi_smooth, log_K)

    def z_score(arr):
        mu, sigma = arr.mean(), arr.std()
        if sigma < 1e-10:
            return np.zeros_like(arr)
        return (arr - mu) / sigma

    score_grad_z = z_score(score_grad)
    disc_grad_z = z_score(disc_grad)
    nmi_grad_z = z_score(nmi_grad)

    # COMPOSITE GRADIENT: V10.0 weights (0.40/0.40/0.20)
    # This is the SAME as V10.0 - NOT V10.3's pure score gradient
    composite_grad_z = 0.40 * score_grad_z + 0.40 * disc_grad_z + 0.20 * nmi_grad_z

    elapsed = time.time() - t0

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"STAGE 4: Staircase Curve Construction", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"  Valid K values: {n}", flush=True)
        print(f"  K range: [{int(K_sorted[0])}, {int(K_sorted[-1])}]", flush=True)
        print(f"  Smoothing window: {window}", flush=True)
        print(f"  Score range: [{score_arr.min():.4f}, {score_arr.max():.4f}]", flush=True)
        print(f"  Disc range: [{disc_arr.min():.4f}, {disc_arr.max():.4f}]", flush=True)
        print(f"  Composite weights: 0.40 × score + 0.40 × disc + 0.20 × nmi (V10.0)", flush=True)
        print(f"  Score gradient z-range: [{score_grad_z.min():.2f}, {score_grad_z.max():.2f}]", flush=True)
        print(f"  Disc gradient z-range: [{disc_grad_z.min():.2f}, {disc_grad_z.max():.2f}]", flush=True)
        print(f"  Composite gradient z-range: [{composite_grad_z.min():.2f}, {composite_grad_z.max():.2f}]", flush=True)
        print(f"  Time: {elapsed:.3f}s", flush=True)

    return {
        "K": K_sorted.tolist(),
        "n_points": n,
        "inp": inp_arr.tolist(),
        "nmi": nmi_arr.tolist(),
        "xi_bidi": xi_arr.tolist(),
        "disc": disc_arr.tolist(),
        "score": score_arr.tolist(),
        "score_smooth": score_smooth.tolist(),
        "disc_smooth": disc_smooth.tolist(),
        "nmi_smooth": nmi_smooth.tolist(),
        "score_grad": score_grad.tolist(),
        "disc_grad": disc_grad.tolist(),
        "nmi_grad": nmi_grad.tolist(),
        "score_grad_z": score_grad_z.tolist(),
        "disc_grad_z": disc_grad_z.tolist(),
        "nmi_grad_z": nmi_grad_z.tolist(),
        "composite_grad_z": composite_grad_z.tolist(),
        "elapsed_s": elapsed,
    }


# ============================================================
# STAGE 5: GRADIENT-BASED LEVEL DETECTION (identical to V10.0)
# ============================================================

def stage5_detect_levels(
    staircase: Dict,
    min_prominence: float = 0.5,
    min_separation_ratio: float = 1.5,
    max_levels: int = 6,
    verbose: bool = True,
) -> Dict:
    """Detect hierarchical levels from peaks in the composite gradient."""
    t0 = time.time()

    K_arr = np.array(staircase["K"])
    composite = np.array(staircase["composite_grad_z"])
    score_gz = np.array(staircase["score_grad_z"])
    disc_gz = np.array(staircase["disc_grad_z"])

    peak_indices, peak_props = find_peaks(
        composite,
        prominence=min_prominence,
        distance=3,
    )

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"STAGE 5: Gradient-Based Level Detection", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"  Peaks found (prominence >= {min_prominence}): {len(peak_indices)}", flush=True)

    if len(peak_indices) == 0:
        peak_indices, peak_props = find_peaks(
            composite,
            prominence=min_prominence * 0.5,
            distance=3,
        )
        if verbose:
            print(f"  Retrying with prominence >= {min_prominence*0.5}: {len(peak_indices)} peaks", flush=True)

    if len(peak_indices) == 0:
        if verbose:
            print(f"  WARNING: No peaks detected. Returning empty.", flush=True)
        return {
            "discovered_levels": [],
            "n_levels": 0,
            "all_peaks": [],
            "elapsed_s": time.time() - t0,
        }

    all_peaks = []
    for i, idx in enumerate(peak_indices):
        K_val = int(K_arr[idx])
        all_peaks.append({
            "K": K_val,
            "index": int(idx),
            "composite_z": float(composite[idx]),
            "score_grad_z": float(score_gz[idx]),
            "disc_grad_z": float(disc_gz[idx]),
            "prominence": float(peak_props["prominences"][i]),
            "inp": float(staircase["inp"][idx]),
            "nmi": float(staircase["nmi"][idx]),
            "xi_bidi": float(staircase["xi_bidi"][idx]),
            "disc": float(staircase["disc"][idx]),
            "score": float(staircase["score"][idx]),
        })

    all_peaks.sort(key=lambda p: p["composite_z"], reverse=True)

    if verbose:
        print(f"\n  All peaks ranked by composite gradient z-score:", flush=True)
        for j, p in enumerate(all_peaks[:10]):
            print(
                f"    #{j+1}: K={p['K']:5d}  composite_z={p['composite_z']:+.3f}  "
                f"disc_gz={p['disc_grad_z']:+.3f}  score_gz={p['score_grad_z']:+.3f}  "
                f"prominence={p['prominence']:.3f}",
                flush=True,
            )

    # Greedy selection with min_separation_ratio constraint
    selected = []
    for peak in all_peaks:
        if len(selected) >= max_levels:
            break
        too_close = False
        for s in selected:
            ratio = max(peak["K"], s["K"]) / max(min(peak["K"], s["K"]), 1)
            if ratio < min_separation_ratio:
                too_close = True
                break
        if not too_close:
            selected.append(peak)

    selected.sort(key=lambda p: p["K"])

    level_names = ["L1", "L2", "L3", "L4", "L5", "L6"]
    for i, level in enumerate(selected):
        level["level_name"] = level_names[i] if i < len(level_names) else f"L{i+1}"

    elapsed = time.time() - t0

    if verbose:
        print(f"\n  Selected levels (min separation ratio >= {min_separation_ratio}×):", flush=True)
        for s in selected:
            print(
                f"    {s['level_name']}: K={s['K']:5d}  composite_z={s['composite_z']:+.3f}  "
                f"INP={s['inp']:.4f}  NMI={s['nmi']:.4f}",
                flush=True,
            )
        print(f"  Time: {elapsed:.3f}s", flush=True)

    return {
        "discovered_levels": selected,
        "n_levels": len(selected),
        "all_peaks": all_peaks,
        "min_prominence": min_prominence,
        "min_separation_ratio": min_separation_ratio,
        "elapsed_s": elapsed,
    }


# ============================================================
# STAGE 6: INP CROSS-VALIDATION (identical to V10.0)
# ============================================================

def stage6_cross_validate(
    embeddings: np.ndarray,
    discovered_levels: List[Dict],
    species_labels: np.ndarray,
    K_species: int,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Validate discovered hierarchy by computing INP between adjacent levels."""
    t0 = time.time()

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"STAGE 6: INP Cross-Validation", flush=True)
        print(f"{'='*60}", flush=True)

    level_K = [l["K"] for l in discovered_levels] + [K_species]
    level_K = sorted(set(level_K))

    level_labels = {}
    for K in level_K:
        if K == K_species:
            level_labels[K] = species_labels
        else:
            labels_K, _ = run_kmeans(embeddings, K, random_state=seed)
            if labels_K is None:
                if verbose:
                    print(f"  WARNING: K-means failed at K={K}, skipping", flush=True)
                continue
            level_labels[K] = labels_K

    transitions = []
    for i in range(len(level_K) - 1):
        K_coarse = level_K[i]
        K_fine = level_K[i + 1]

        if K_coarse not in level_labels or K_fine not in level_labels:
            continue

        inp_val = compute_inp(level_labels[K_fine], level_labels[K_coarse])
        nmi_val = float(normalized_mutual_info_score(
            level_labels[K_fine], level_labels[K_coarse], average_method="arithmetic"
        ))

        transition = {
            "K_coarse": K_coarse,
            "K_fine": K_fine,
            "K_ratio": K_fine / K_coarse,
            "inp": float(inp_val),
            "nmi": float(nmi_val),
        }
        transitions.append(transition)

        if verbose:
            print(
                f"  K={K_coarse:5d} → K={K_fine:5d}  "
                f"(ratio {K_fine/K_coarse:.2f}×)  "
                f"INP={inp_val:.4f}  NMI={nmi_val:.4f}",
                flush=True,
            )

    if transitions:
        mean_inp = float(np.mean([t["inp"] for t in transitions]))
        min_inp = float(np.min([t["inp"] for t in transitions]))
        all_inp_above_08 = all(t["inp"] >= 0.8 for t in transitions)
    else:
        mean_inp = 0.0
        min_inp = 0.0
        all_inp_above_08 = False

    monotonic = True
    if len(transitions) >= 2:
        for i in range(len(transitions) - 1):
            if transitions[i]["inp"] < transitions[i + 1]["inp"] - 0.01:
                monotonic = False
                break

    elapsed = time.time() - t0

    if verbose:
        print(f"\n  Summary:", flush=True)
        print(f"    Mean INP: {mean_inp:.4f}", flush=True)
        print(f"    Min INP: {min_inp:.4f}", flush=True)
        print(f"    All INP >= 0.8: {all_inp_above_08}", flush=True)
        print(f"    Monotonic (coarse→fine decreasing): {monotonic}", flush=True)
        print(f"  Time: {elapsed:.1f}s", flush=True)

    return {
        "transitions": transitions,
        "mean_inp": mean_inp,
        "min_inp": min_inp,
        "all_above_08": all_inp_above_08,
        "monotonic": monotonic,
        "elapsed_s": elapsed,
    }


# ============================================================
# STAGE 7: CONFIDENCE SCORING & ORACLE COMPARISON (identical to V10.0)
# ============================================================

def stage7_confidence(
    stage0: Dict,
    stage5: Dict,
    stage6: Dict,
    verbose: bool = True,
) -> Dict:
    """Compute overall confidence and compare against oracle K values."""
    t0 = time.time()

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"STAGE 7: Confidence Scoring & Oracle Comparison", flush=True)
        print(f"{'='*60}", flush=True)

    discovered = stage5["discovered_levels"]
    cross_val = stage6

    confidence = 0.0
    n_levels = len(discovered)
    if n_levels >= 3:
        confidence += 0.25
    elif n_levels == 2:
        confidence += 0.15
    elif n_levels == 1:
        confidence += 0.05

    if discovered:
        mean_z = float(np.mean([l["composite_z"] for l in discovered]))
        if mean_z > 1.5:
            confidence += 0.25
        elif mean_z > 1.0:
            confidence += 0.20
        elif mean_z > 0.5:
            confidence += 0.10

    if cross_val["all_above_08"]:
        confidence += 0.25
    elif cross_val["mean_inp"] > 0.7:
        confidence += 0.15
    elif cross_val["mean_inp"] > 0.5:
        confidence += 0.05

    if cross_val["monotonic"]:
        confidence += 0.25
    else:
        confidence += 0.05

    if confidence > 0.75:
        overall = "HIGH"
    elif confidence > 0.50:
        overall = "MEDIUM"
    elif confidence > 0.25:
        overall = "LOW"
    else:
        overall = "VERY_LOW"

    K_species = stage0["K_species"]
    oracle_levels = [
        ("order", ORACLE_K["order_betancur"]),
        ("family", ORACLE_K["family"]),
        ("genus", ORACLE_K["genus"]),
    ]

    discovered_K = sorted([l["K"] for l in discovered])
    oracle_mapping = {}

    for level_name, oracle_val in oracle_levels:
        if not discovered_K:
            oracle_mapping[level_name] = {
                "oracle_K": oracle_val,
                "nearest_discovered": None,
                "error_pct": None,
            }
            continue
        nearest = min(discovered_K, key=lambda k: abs(k - oracle_val))
        error_pct = abs(nearest - oracle_val) / oracle_val * 100
        oracle_mapping[level_name] = {
            "oracle_K": oracle_val,
            "nearest_discovered": nearest,
            "error_pct": round(error_pct, 1),
        }

    species_error = abs(K_species - ORACLE_K["species"]) / ORACLE_K["species"] * 100
    oracle_mapping["species"] = {
        "oracle_K": ORACLE_K["species"],
        "nearest_discovered": K_species,
        "error_pct": round(species_error, 1),
    }

    elapsed = time.time() - t0

    if verbose:
        print(f"  Confidence score: {confidence:.2f} ({overall})", flush=True)
        print(f"  Components:", flush=True)
        print(f"    n_levels: {n_levels} ({'>= 3' if n_levels >= 3 else n_levels})", flush=True)
        if discovered:
            print(f"    mean peak z: {float(np.mean([l['composite_z'] for l in discovered])):.3f}", flush=True)
        print(f"    INP cross-val: mean={cross_val['mean_inp']:.4f}, all>=0.8: {cross_val['all_above_08']}", flush=True)
        print(f"    INP monotonic: {cross_val['monotonic']}", flush=True)

        print(f"\n  Oracle Comparison:", flush=True)
        print(f"  {'Level':10s} {'Oracle K':>10s} {'Discovered K':>14s} {'Error':>10s}", flush=True)
        print(f"  {'-'*44}", flush=True)
        for level_name in ["order", "family", "genus", "species"]:
            m = oracle_mapping[level_name]
            disc_str = str(m["nearest_discovered"]) if m["nearest_discovered"] is not None else "N/A"
            err_str = f"{m['error_pct']:.1f}%" if m["error_pct"] is not None else "N/A"
            print(f"  {level_name:10s} {m['oracle_K']:>10d} {disc_str:>14s} {err_str:>10s}", flush=True)

        print(f"\n  Discovered K values: {discovered_K}", flush=True)
        print(f"  K_species: {K_species}", flush=True)

    return {
        "confidence_score": confidence,
        "confidence_level": overall,
        "n_levels": n_levels,
        "oracle_mapping": oracle_mapping,
        "elapsed_s": elapsed,
    }


# ============================================================
# MAIN PIPELINE
# ============================================================

def hadak_v10_0_1_pipeline(
    embeddings: np.ndarray,
    seed: int = 42,
    n_log_candidates: int = 300,
    K_min: int = 5,
    compute_disc: bool = True,
    disc_subsample: int = 50000,
    smooth_window: int = 11,
    min_prominence: float = 0.5,
    min_separation_ratio: float = 1.5,
    max_levels: int = 6,
    verbose: bool = True,
) -> Dict:
    """
    HADAK v10.0.1: Grid Contamination Isolation Test.

    Identical to V10.0 pipeline EXCEPT Stage 2 uses clean log-spaced grid.
    Scoring: INP × Xi_bidi (V10.0), Weights: 0.40/0.40/0.20 (V10.0).
    """
    t_start = time.time()
    timestamp = datetime.now().isoformat()

    print(f"\n{'#'*60}", flush=True)
    print(f"# HADAK v10.0.1: Grid Contamination Isolation Test", flush=True)
    print(f"# Score: INP(K) × Xi_bidi(K) [V10.0 scoring]", flush=True)
    print(f"# Weights: 0.40 × score + 0.40 × disc + 0.20 × nmi [V10.0]", flush=True)
    print(f"# Grid: purely log-spaced ({n_log_candidates} candidates) [CLEAN]", flush=True)
    print(f"# Seed: {seed}", flush=True)
    print(f"# Embeddings: {embeddings.shape}", flush=True)
    print(f"# Timestamp: {timestamp}", flush=True)
    print(f"{'#'*60}", flush=True)

    # === STAGE 0: RankMe ===
    s0 = stage0_rankme(embeddings, seed=seed, verbose=verbose)
    K_species = s0["K_species"]

    # === STAGE 1: Species clustering ===
    s1 = stage1_species_clustering(embeddings, K_species, seed=seed, verbose=verbose)
    if "error" in s1:
        return {"error": s1["error"], "stage": 1}
    species_labels = s1["labels"]

    # === STAGE 2: K candidates (CLEAN - no oracle injection) ===
    K_candidates = stage2_generate_candidates(
        K_species, n_log=n_log_candidates, K_min=K_min, verbose=verbose
    )

    # === STAGE 3: Per-K evaluation ===
    s3 = stage3_evaluate_candidates(
        embeddings, species_labels, K_candidates,
        seed=seed, compute_disc=compute_disc,
        disc_subsample=disc_subsample, verbose=verbose,
    )

    # === STAGE 4: Staircase curves (V10.0 composite gradient) ===
    s4 = stage4_build_staircase(
        s3, smooth_window=smooth_window, verbose=verbose,
    )
    if "error" in s4:
        return {"error": s4["error"], "stage": 4}

    # === STAGE 5: Level detection (V10.0 composite gradient peaks) ===
    s5 = stage5_detect_levels(
        s4,
        min_prominence=min_prominence,
        min_separation_ratio=min_separation_ratio,
        max_levels=max_levels,
        verbose=verbose,
    )

    # === STAGE 6: INP cross-validation ===
    s6 = stage6_cross_validate(
        embeddings, s5["discovered_levels"], species_labels, K_species,
        seed=seed, verbose=verbose,
    )

    # === STAGE 7: Confidence & oracle ===
    s7 = stage7_confidence(s0, s5, s6, verbose=verbose)

    # === TIMING ===
    elapsed_total = time.time() - t_start

    if verbose:
        print(f"\n{'='*60}", flush=True)
        print(f"PIPELINE COMPLETE", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"  Total time: {elapsed_total:.1f}s ({elapsed_total/3600:.2f}h)", flush=True)
        print(f"  Confidence: {s7['confidence_level']} ({s7['confidence_score']:.2f})", flush=True)
        print(f"  Discovered {s5['n_levels']} levels: {[l['K'] for l in s5['discovered_levels']]}", flush=True)

    result = {
        "method": "hadak_v10_0_1_clean_grid",
        "version": "10.0.1",
        "ablation_purpose": "Grid contamination isolation test — V10.0 with clean grid",
        "timestamp": timestamp,
        "seed": seed,
        "self_supervised": True,
        "uses_labels": False,
        "uses_biological_ratios": False,
        "uses_hardcoded_levels": False,
        "uses_oracle_grid_injection": False,  # V10.0.1: CLEAN
        "scoring_method": "inp_xi_bidi",  # V10.0 scoring (NOT V10.3's inp_disc)
        "composite_weights": {"score": 0.40, "disc": 0.40, "nmi": 0.20},  # V10.0 weights
        "config": {
            "n_log_candidates": n_log_candidates,
            "K_min": K_min,
            "compute_disc": compute_disc,
            "disc_subsample": disc_subsample,
            "smooth_window": smooth_window,
            "min_prominence": min_prominence,
            "min_separation_ratio": min_separation_ratio,
            "max_levels": max_levels,
        },
        "K_species": K_species,
        "rankme": s0["rankme"],
        "n_candidates": len(K_candidates),
        "K_candidates": K_candidates,
        "discovered_levels": s5["discovered_levels"],
        "n_levels": s5["n_levels"],
        "all_peaks": s5["all_peaks"],
        "staircase": {
            "K": s4["K"],
            "inp": s4["inp"],
            "nmi": s4["nmi"],
            "xi_bidi": s4["xi_bidi"],
            "disc": s4["disc"],
            "score": s4["score"],
            "score_smooth": s4["score_smooth"],
            "disc_smooth": s4["disc_smooth"],
            "composite_grad_z": s4["composite_grad_z"],
            "score_grad_z": s4["score_grad_z"],
            "disc_grad_z": s4["disc_grad_z"],
        },
        "cross_validation": {
            "transitions": s6["transitions"],
            "mean_inp": s6["mean_inp"],
            "min_inp": s6["min_inp"],
            "all_above_08": s6["all_above_08"],
            "monotonic": s6["monotonic"],
        },
        "confidence": s7["confidence_level"],
        "confidence_score": s7["confidence_score"],
        "oracle_mapping": s7["oracle_mapping"],
        "timing": {
            "stage0_s": s0["elapsed_s"],
            "stage1_s": s1["elapsed_s"],
            "stage3_s": sum(v.get("elapsed_s", 0) for v in s3.values() if isinstance(v, dict)),
            "stage4_s": s4["elapsed_s"],
            "stage5_s": s5["elapsed_s"],
            "stage6_s": s6["elapsed_s"],
            "stage7_s": s7["elapsed_s"],
            "total_s": elapsed_total,
            "total_h": elapsed_total / 3600,
        },
    }

    return result


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="HADAK v10.0.1: Grid Contamination Isolation Test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Purpose:
  Identical to V10.0 except the K candidate grid is clean (no oracle injection).
  This isolates whether V10.0's results depend on having oracle K values in the grid.

  V10.0 grid:  120 log-spaced + oracle-adjacent [62,68,252,982] ± offsets + range(50,300,5)
  V10.0.1 grid: 300 log-spaced only (same as V10.3)

  Everything else (scoring, weights, level detection) is IDENTICAL to V10.0.
        """,
    )
    parser.add_argument("--embeddings", type=str, default=str(DEFAULT_PATHS["embeddings"]))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_PATHS["output_dir"]))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-candidates", type=int, default=300)
    parser.add_argument("--k-min", type=int, default=5)
    parser.add_argument("--skip-disc", action="store_true")
    parser.add_argument("--disc-subsample", type=int, default=50000)
    parser.add_argument("--smooth-window", type=int, default=11)
    parser.add_argument("--min-prominence", type=float, default=0.5)
    parser.add_argument("--min-separation", type=float, default=1.5)
    parser.add_argument("--max-levels", type=int, default=6)

    args = parser.parse_args()

    # Load embeddings
    print(f"Loading embeddings from {args.embeddings}...", flush=True)
    t_load = time.time()
    embeddings = np.load(args.embeddings, mmap_mode="r")
    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"  Shape: {embeddings.shape}, dtype: {embeddings.dtype}", flush=True)
    print(f"  Memory: {embeddings.nbytes / 1e9:.2f} GB", flush=True)
    print(f"  Load time: {time.time() - t_load:.1f}s", flush=True)

    # Run pipeline
    result = hadak_v10_0_1_pipeline(
        embeddings,
        seed=args.seed,
        n_log_candidates=args.n_candidates,
        K_min=args.k_min,
        compute_disc=not args.skip_disc,
        disc_subsample=args.disc_subsample,
        smooth_window=args.smooth_window,
        min_prominence=args.min_prominence,
        min_separation_ratio=args.min_separation,
        max_levels=args.max_levels,
        verbose=True,
    )

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"hadak_v10_0_1_seed{args.seed}.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}", flush=True)

    staircase_file = output_dir / f"hadak_v10_0_1_staircase_seed{args.seed}.npz"
    np.savez_compressed(
        staircase_file,
        K=np.array(result["staircase"]["K"]),
        inp=np.array(result["staircase"]["inp"]),
        nmi=np.array(result["staircase"]["nmi"]),
        xi_bidi=np.array(result["staircase"]["xi_bidi"]),
        disc=np.array(result["staircase"]["disc"]),
        score=np.array(result["staircase"]["score"]),
        score_smooth=np.array(result["staircase"]["score_smooth"]),
        composite_grad_z=np.array(result["staircase"]["composite_grad_z"]),
        disc_grad_z=np.array(result["staircase"]["disc_grad_z"]),
    )
    print(f"Staircase data saved to: {staircase_file}", flush=True)

    if result.get("error"):
        sys.exit(1)
    elif result["confidence"] in ("HIGH", "MEDIUM"):
        sys.exit(0)
    else:
        print(f"\nWARNING: Low confidence result ({result['confidence']})", flush=True)
        sys.exit(0)


if __name__ == "__main__":
    main()
