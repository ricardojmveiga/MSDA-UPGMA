#!/usr/bin/env python3
"""
MSDA v10 Staircase + Analysis -- 224px Resolution Control (Array Job Version)
==============================================================================

Paper:  Emergent Hierarchical Taxonomy in Self-Supervised Vision Transformer
        Embeddings: Evidence at the Scale of Thousands of Fish Species
Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)

Purpose
-------
Generates the NMI/INP staircase for a SINGLE seed, then immediately runs
MSDA v10 (Algorithm 1) on it. Designed to run as one task in a SLURM array
job (5 tasks x 1 node each), one seed per task.

The algorithm is identical to generate_staircase_lean.py + msda_v10_canonical.py
but combined into one script for array-job efficiency. The staircase NPZ is
saved first (checkpoint), then MSDA runs on it. If the NPZ already exists on
re-run, the staircase generation step is skipped.

Seeds: [42, 123, 456, 789, 2024] (array index 0-4)

Output per task
---------------
  <output_dir>/staircase_224px_seed<N>.npz        -- K, nmi, inp arrays
  <output_dir>/staircase_224px_seed<N>_meta.json  -- timing, RankMe, K_species
  <output_dir>/msda_224px_seed<N>.json            -- MSDA v10 result + GO/NO-GO

Usage
-----
  # Single seed (from SLURM array):
  python3 -u msda_224px_array_v1.py --array-index 0

  # Direct seed override (for testing):
  python3 -u msda_224px_array_v1.py --seed 42

Author: Ricardo J. M. Veiga
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_prominences
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score

try:
    from KDEpy import FFTKDE
    HAS_KDEPY = True
except ImportError:
    HAS_KDEPY = False

# =============================================================================
# CONFIGURATION
# =============================================================================

SEEDS = [42, 123, 456, 789, 2024]

EMBEDDINGS_PATH = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/224px_resolution_control/cls_embeddings_224px.npy"
)

TAXONOMY_PATH = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/00_embeddings/metadata/species_order_mapping_dual_taxonomy.csv"
)

OUTPUT_DIR = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/224px_resolution_control/msda_results"
)

STAIRCASE_DIR = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/224px_resolution_control/staircases"
)

# Oracle K values from canonical taxonomy (Betancur-R for Order)
ORACLE_K = {
    "order": 68,
    "family": 252,
    "genus": 982,
    "species": 2540,
}

# Known from prior 512px run - RankMe for 224px confirmed from job <JOB>
RANKME_224PX_KNOWN = 2751  # override if recomputed

# Staircase generation parameters (matches generate_staircase_lean.py)
N_LOG_CANDIDATES = 300   # slightly more candidates than the sequential job (236)
K_MIN = 5

# MSDA v10 parameters (Algorithm 1, canonical defaults)
MSDA_SIGMAS: List[float] = [1.0, 1.5, 2.0, 3.0, 5.0]
MSDA_N_SIGMA: float = 5.0
MSDA_GO_THRESHOLD: float = 20.0

# MiniBatchKMeans parameters
MBKM_N_INIT = 3
MBKM_BATCH_SIZE = 4096
MBKM_MAX_ITER = 200


# =============================================================================
# STAIRCASE GENERATION (identical logic to generate_staircase_lean.py)
# =============================================================================

def compute_rankme(
    embeddings: np.ndarray,
    subsample: int = 50000,
    seed: int = 42,
) -> float:
    """RankMe: effective rank via Shannon entropy of singular values."""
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
    return float(np.exp(entropy))


def compute_inp_fast(
    labels_fine: np.ndarray,
    labels_coarse: np.ndarray,
) -> float:
    """
    Inter-Level Nesting Purity (INP) - vectorized with np.bincount.

    Each fine cluster's purity = fraction of its members that belong to the
    dominant coarse cluster. INP = mean purity over fine clusters.
    """
    # Re-encode both label sets to contiguous 0..K-1
    _, fine_enc = np.unique(labels_fine, return_inverse=True)
    _, coarse_enc = np.unique(labels_coarse, return_inverse=True)

    K_fine = int(fine_enc.max()) + 1
    K_coarse = int(coarse_enc.max()) + 1

    # Build contingency matrix via linear indexing + bincount
    flat = fine_enc * K_coarse + coarse_enc
    contingency = np.bincount(flat, minlength=K_fine * K_coarse).reshape(K_fine, K_coarse)

    row_sums = contingency.sum(axis=1)
    max_overlaps = contingency.max(axis=1)
    purities = max_overlaps / np.maximum(row_sums, 1)
    return float(np.mean(purities))


def run_kmeans(
    embeddings: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> Optional[np.ndarray]:
    """MiniBatchKMeans wrapper. Returns labels or None on failure."""
    n_clusters = max(2, min(n_clusters, len(embeddings) - 1))
    try:
        km = MiniBatchKMeans(
            n_clusters=n_clusters,
            n_init=MBKM_N_INIT,
            random_state=random_state,
            batch_size=min(MBKM_BATCH_SIZE, len(embeddings)),
            max_iter=MBKM_MAX_ITER,
        )
        return km.fit_predict(embeddings)
    except Exception as exc:
        print(f"  WARNING: K-means failed for K={n_clusters}: {exc}", flush=True)
        return None


def generate_k_candidates(K_species: int, n_log: int = N_LOG_CANDIDATES, K_min: int = K_MIN) -> List[int]:
    """Log-spaced K candidates from K_min to K_species-1."""
    log_K = np.logspace(np.log10(K_min), np.log10(K_species - 1), n_log)
    return sorted(set(int(round(k)) for k in log_K if K_min <= int(round(k)) < K_species))


def generate_staircase(
    embeddings: np.ndarray,
    seed: int,
    output_dir: Path,
    staircase_dir: Path,
    rankme_known: Optional[int] = None,
) -> Tuple[Path, int, float]:
    """
    Generate NMI/INP staircase for one seed. Saves NPZ + metadata JSON.

    Returns (npz_path, K_species, rankme_value).

    If the NPZ already exists and is valid, skips generation (checkpoint).
    """
    staircase_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_path = staircase_dir / f"staircase_224px_seed{seed}.npz"
    meta_path = staircase_dir / f"staircase_224px_seed{seed}_meta.json"

    # --- Checkpoint: skip if NPZ already exists and is non-empty ---
    if npz_path.exists() and npz_path.stat().st_size > 1000:
        print(f"[CHECKPOINT] Staircase already exists: {npz_path}", flush=True)
        data = np.load(npz_path)
        if "K" in data and len(data["K"]) > 0:
            K_species = int(data["K"].max()) + 1
            rankme_val = float(K_species)
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
                K_species = meta.get("K_species", K_species)
                rankme_val = meta.get("rankme", rankme_val)
            print(f"  Loaded {len(data['K'])} K values, K_species={K_species}", flush=True)
            return npz_path, K_species, rankme_val

    print("=" * 64, flush=True)
    print(f"LEAN STAIRCASE GENERATOR -- seed={seed}", flush=True)
    print(f"  Date: {datetime.now().isoformat()}", flush=True)
    print("=" * 64, flush=True)

    t_total = time.time()

    # Stage 0: RankMe (always seed=42 for consistency across seeds)
    if rankme_known is not None:
        rankme_val = float(rankme_known)
        K_species = rankme_known
        print(f"\nRankMe (known) = {rankme_val:.1f} → K_species = {K_species}", flush=True)
    else:
        t0 = time.time()
        rankme_val = compute_rankme(embeddings, seed=42)
        K_species = max(10, int(round(rankme_val)))
        print(f"\nRankMe = {rankme_val:.1f} → K_species = {K_species}", flush=True)
        print(f"  Time: {time.time() - t0:.1f}s", flush=True)

    # Stage 1: Anchor clustering at K_species
    print(f"\nAnchor clustering: K={K_species}, seed={seed}...", flush=True)
    t0 = time.time()
    anchor_labels = run_kmeans(embeddings, K_species, random_state=seed)
    if anchor_labels is None:
        raise RuntimeError(f"Anchor K-means failed for seed={seed}, K={K_species}")
    K_actual = int(np.unique(anchor_labels).shape[0])
    print(f"  K_actual={K_actual}  Time: {time.time() - t0:.1f}s", flush=True)

    # Stage 2: K candidates
    candidates = generate_k_candidates(K_species)
    print(f"\nK candidates: {len(candidates)} (range [{candidates[0]}, {candidates[-1]}])", flush=True)

    # Stage 3: Staircase sweep
    print(f"\nEvaluating {len(candidates)} K values...", flush=True)
    t0 = time.time()

    K_arr: List[float] = []
    nmi_arr: List[float] = []
    inp_arr: List[float] = []

    for i, K in enumerate(candidates):
        t_k = time.time()
        labels_K = run_kmeans(embeddings, K, random_state=seed)
        if labels_K is None:
            continue

        nmi_val = float(normalized_mutual_info_score(
            anchor_labels, labels_K, average_method="arithmetic",
        ))
        inp_val = compute_inp_fast(anchor_labels, labels_K)

        K_arr.append(float(K))
        nmi_arr.append(nmi_val)
        inp_arr.append(inp_val)

        elapsed_k = time.time() - t_k
        if i % 20 == 0 or i == len(candidates) - 1:
            pct = (i + 1) / len(candidates) * 100
            elapsed_total = time.time() - t0
            eta = elapsed_total / (i + 1) * (len(candidates) - i - 1)
            print(
                f"  [{i+1:3d}/{len(candidates)}] ({pct:5.1f}%) K={K:5d}  "
                f"NMI={nmi_val:.4f}  INP={inp_val:.4f}  "
                f"({elapsed_k:.1f}s, ETA {eta/60:.0f}m)",
                flush=True,
            )

    elapsed_stage3 = time.time() - t0
    elapsed_total = time.time() - t_total
    print(f"\nStaircase complete: {len(K_arr)} valid K values", flush=True)
    print(f"  Stage 3 time: {elapsed_stage3:.1f}s ({elapsed_stage3/3600:.2f}h)", flush=True)
    print(f"  Total time:   {elapsed_total:.1f}s ({elapsed_total/3600:.2f}h)", flush=True)

    # Save NPZ
    np.savez_compressed(
        npz_path,
        K=np.array(K_arr, dtype=np.float64),
        nmi=np.array(nmi_arr, dtype=np.float64),
        inp=np.array(inp_arr, dtype=np.float64),
    )
    print(f"\nStaircase saved: {npz_path}", flush=True)

    # Save metadata
    meta = {
        "seed": seed,
        "K_species": K_species,
        "K_actual": K_actual,
        "rankme": rankme_val,
        "n_candidates": len(candidates),
        "n_valid": len(K_arr),
        "K_range": [int(min(K_arr)), int(max(K_arr))] if K_arr else [None, None],
        "timing": {
            "stage3_s": elapsed_stage3,
            "total_s": elapsed_total,
            "total_h": elapsed_total / 3600,
        },
        "embeddings": EMBEDDINGS_PATH,
        "date": datetime.now().isoformat(),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved: {meta_path}", flush=True)

    return npz_path, K_species, rankme_val


# =============================================================================
# MSDA v10 -- Algorithm 1 (adapted from msda_v10_canonical.py)
# =============================================================================

# Default hyper-parameters (none dataset-tuned)
DEFAULT_SIGMAS: List[float] = [1.0, 1.5, 2.0, 3.0, 5.0]
DEFAULT_N_SIGMA: float = 5.0
DEFAULT_GO_THRESHOLD: float = 20.0

_MIN_CONSENSUS: int = 3
_MERGE_DISTANCE: float = float(np.log(1.5))
_MIN_PROMINENCE: float = 0.01


def _compute_derivatives(
    logK: np.ndarray,
    y: np.ndarray,
    sigma: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian-smoothed first and second derivatives."""
    y_smooth = gaussian_filter1d(y, sigma=sigma)
    dy = np.gradient(y_smooth, logK)
    d2y = np.gradient(dy, logK)
    return dy, d2y, y_smooth


def extract_all_signals(
    K: np.ndarray,
    nmi: np.ndarray,
    inp: np.ndarray,
    k_species: int,
    sigmas: List[float] = DEFAULT_SIGMAS,
) -> Tuple[List[Tuple[float, float, float]], ...]:
    """Stage 0: Extract derivative signals at multiple smoothing scales."""
    logK = np.log(K)
    k_upper = k_species * 0.9

    nmi_inflections: List[Tuple[float, float, float]] = []
    nmi_d2_peaks: List[Tuple[float, float, float]] = []
    inp_d1_peaks: List[Tuple[float, float, float]] = []

    for sigma in sigmas:
        _, d2y_nmi, _ = _compute_derivatives(logK, nmi, sigma)

        for i in range(1, len(d2y_nmi)):
            if d2y_nmi[i - 1] > 0 and d2y_nmi[i] <= 0:
                denom = d2y_nmi[i - 1] - d2y_nmi[i]
                frac = d2y_nmi[i - 1] / denom if denom != 0 else 0.5
                logK_cross = logK[i - 1] + frac * (logK[i] - logK[i - 1])
                K_cross = float(np.exp(logK_cross))
                magnitude = abs(d2y_nmi[i - 1])
                if 10 < K_cross < k_upper:
                    nmi_inflections.append((K_cross, magnitude, sigma))

        neg_d2 = -d2y_nmi
        peaks_idx, _ = find_peaks(neg_d2, distance=3)
        for pi in peaks_idx:
            if 10 < K[pi] < k_upper and neg_d2[pi] > 0:
                nmi_d2_peaks.append((float(K[pi]), float(neg_d2[pi]), sigma))

        dy_inp, _, _ = _compute_derivatives(logK, inp, sigma)
        neg_d1 = -dy_inp
        peaks_idx, _ = find_peaks(neg_d1, distance=3)
        for pi in peaks_idx:
            if 10 < K[pi] < k_upper and neg_d1[pi] > 0:
                inp_d1_peaks.append((float(K[pi]), float(neg_d1[pi]), sigma))

    return nmi_inflections, nmi_d2_peaks, inp_d1_peaks


def detect_inp_transitions(
    K: np.ndarray,
    inp: np.ndarray,
    k_species: int,
    sigmas: List[float] = DEFAULT_SIGMAS,
    min_consensus: int = _MIN_CONSENSUS,
    merge_distance: float = _MERGE_DISTANCE,
    min_prominence: float = _MIN_PROMINENCE,
) -> List[Dict[str, Any]]:
    """Stage 1: Detect consensus INP transitions across smoothing scales."""
    logK = np.log(K)
    k_upper = k_species * 0.9
    all_peaks: List[Tuple[float, float, int]] = []

    for s_idx, sigma in enumerate(sigmas):
        dy_inp, _, _ = _compute_derivatives(logK, inp, sigma)
        neg_d1 = -dy_inp
        peaks_idx, _ = find_peaks(neg_d1, distance=3)
        if len(peaks_idx) == 0:
            continue
        prominences, _, _ = peak_prominences(neg_d1, peaks_idx)
        for pi, prom in zip(peaks_idx, prominences):
            if prom >= min_prominence and 10 < K[pi] < k_upper:
                all_peaks.append((float(logK[pi]), float(prom), s_idx))

    if not all_peaks:
        return []

    all_peaks.sort(key=lambda x: x[0])
    groups: List[List[Tuple[float, float, int]]] = []
    current_group = [all_peaks[0]]
    for p in all_peaks[1:]:
        if abs(p[0] - current_group[0][0]) <= merge_distance:
            current_group.append(p)
        else:
            groups.append(current_group)
            current_group = [p]
    groups.append(current_group)

    transitions: List[Dict[str, Any]] = []
    for group in groups:
        sigma_set = set(p[2] for p in group)
        if len(sigma_set) >= min_consensus:
            mean_logK = float(np.mean([p[0] for p in group]))
            total_prom = float(sum(p[1] for p in group))
            transitions.append({
                "K": round(float(np.exp(mean_logK))),
                "logK": round(mean_logK, 4),
                "prominence": round(total_prom, 4),
                "count": len(sigma_set),
            })

    return transitions


def discover_L_elbow(
    positions: np.ndarray,
    L_min: int = 2,
    L_max: int = 8,
) -> Tuple[int, Dict[str, Any]]:
    """Stage 2: Data-driven L selection via the elbow method."""
    X = positions.reshape(-1, 1)
    inertias: Dict[int, float] = {}
    for L in range(L_min, L_max + 1):
        km = KMeans(n_clusters=L, random_state=42, n_init=10)
        km.fit(X)
        inertias[L] = float(km.inertia_)

    Ls = sorted(inertias.keys())
    vals = [inertias[ll] for ll in Ls]
    d1 = np.diff(vals)
    d2 = np.diff(d1)

    if len(d2) == 0:
        return L_min, {"method": "elbow", "L": L_min, "fallback": "no_d2"}

    L_elbow = Ls[int(np.argmax(d2)) + 1]
    diagnostics = {
        "method": "elbow",
        "L": L_elbow,
        "inertias": {str(k): round(v, 4) for k, v in inertias.items()},
        "d2_values": {str(Ls[i + 1]): round(float(d2[i]), 6) for i in range(len(d2))},
        "d2_argmax_L": L_elbow,
    }
    return L_elbow, diagnostics


def compute_m_isj(
    positions: np.ndarray,
    n_sigma: float = DEFAULT_N_SIGMA,
) -> Tuple[Optional[float], Optional[float], Dict[str, Any]]:
    """Stage 3: ISJ-derived adaptive bandwidth."""
    if not HAS_KDEPY:
        return None, None, {"method": "failed", "reason": "KDEpy not installed"}
    if len(positions) < 3:
        return None, None, {
            "method": "failed",
            "reason": f"too few inflection points ({len(positions)} < 3)",
        }

    h_ISJ = float(FFTKDE(bw="ISJ").fit(positions).bw)
    m = float(np.exp(n_sigma * h_ISJ))
    diagnostics = {
        "method": "ISJ",
        "h_ISJ": round(h_ISJ, 6),
        "n_sigma": n_sigma,
        "m": round(m, 4),
        "n_inflections": len(positions),
    }
    return h_ISJ, m, diagnostics


def _weighted_geo_mean(
    k_values: List[float],
    weights: Optional[List[float]] = None,
) -> Optional[float]:
    """Weighted geometric mean in K-space."""
    if not k_values:
        return None
    logK = np.log(np.array(k_values, dtype=float))
    if weights is not None:
        w = np.array(weights, dtype=float)
        if w.sum() > 0:
            return float(np.exp(np.average(logK, weights=w)))
    return float(np.exp(np.mean(logK)))


def _pool_signals_in_range(
    all_signals: List[Tuple[str, List[Tuple[float, float, float]]]],
    lo: float,
    hi: float,
) -> Tuple[Optional[int], int, Dict[str, int]]:
    """Pool ALL derivative signals within [lo, hi]."""
    candidates: List[Tuple[float, float]] = []
    by_type: Dict[str, int] = {"nmi_infl": 0, "nmi_d2": 0, "inp_d1": 0}

    for label, signals in all_signals:
        for k_val, mag, _sig in signals:
            if lo <= k_val <= hi:
                candidates.append((k_val, mag))
                by_type[label] += 1

    if not candidates:
        return None, 0, by_type

    k_est = round(_weighted_geo_mean(
        [c[0] for c in candidates],
        [c[1] for c in candidates],
    ))
    return k_est, len(candidates), by_type


def discover_centers_and_refine(
    all_signals: List[Tuple[str, List[Tuple[float, float, float]]]],
    positions: np.ndarray,
    L_star: int,
    m: float,
    k_species: int,
) -> Tuple[Dict[str, int], List[int], Dict[str, Any]]:
    """Stages 4+5: K-means center discovery + cascaded window refinement."""
    km = KMeans(n_clusters=L_star, random_state=42, n_init=10)
    km.fit(positions.reshape(-1, 1))
    centers = sorted(km.cluster_centers_.ravel())
    centers_K = [int(round(np.exp(c))) for c in centers]

    diagnostics: Dict[str, Any] = {"m": round(m, 4), "centers_K": centers_K}

    # Order: lowest center
    k_order, n_ord, bt_ord = _pool_signals_in_range(
        all_signals, centers_K[0] / m, centers_K[0] * m,
    )
    if k_order is None:
        k_order = centers_K[0]
    diagnostics["order"] = {
        "center": centers_K[0],
        "window": [round(centers_K[0] / m), round(centers_K[0] * m)],
        "refined": k_order,
        "n_signals": n_ord,
        "by_type": bt_ord,
    }

    # Genus: highest center
    k_genus, n_gen, bt_gen = _pool_signals_in_range(
        all_signals, centers_K[-1] / m, centers_K[-1] * m,
    )
    if k_genus is None:
        k_genus = centers_K[-1]
    diagnostics["genus"] = {
        "center": centers_K[-1],
        "window": [round(centers_K[-1] / m), round(centers_K[-1] * m)],
        "refined": k_genus,
        "n_signals": n_gen,
        "by_type": bt_gen,
    }

    # Family: cascade gap between order and genus
    fam_lo = k_order * m
    fam_hi = k_genus / m
    diagnostics["family"] = {"cascade_window": [round(fam_lo), round(fam_hi)]}

    if fam_lo >= fam_hi:
        if len(centers_K) > 2:
            k_family = centers_K[len(centers_K) // 2]
        else:
            k_family = round(np.sqrt(k_order * k_genus))
        diagnostics["family"]["fallback"] = "window_collapsed"
    else:
        k_family, n_fam, bt_fam = _pool_signals_in_range(all_signals, fam_lo, fam_hi)
        if k_family is None:
            if len(centers_K) > 2:
                k_family = centers_K[len(centers_K) // 2]
            else:
                k_family = round(np.sqrt(k_order * k_genus))
            diagnostics["family"]["fallback"] = "no_signals_in_window"
        else:
            diagnostics["family"]["refined"] = k_family
            diagnostics["family"]["n_signals"] = n_fam
            diagnostics["family"]["by_type"] = bt_fam

    discovered = {
        "order": k_order,
        "family": k_family,
        "genus": k_genus,
        "species": k_species,
    }
    return discovered, centers_K, diagnostics


def run_msda_v10(
    K: np.ndarray,
    nmi: np.ndarray,
    inp: np.ndarray,
    k_species: int,
    seed_label: Any,
    sigmas: List[float] = DEFAULT_SIGMAS,
    n_sigma: float = DEFAULT_N_SIGMA,
    oracle_K: Optional[Dict[str, int]] = None,
    go_threshold: float = DEFAULT_GO_THRESHOLD,
) -> Dict[str, Any]:
    """
    Run the complete MSDA v10 pipeline (Algorithm 1) on a single staircase.
    Identical to msda_v10_canonical.py::run_msda_v10().
    """
    K = K.astype(float)
    nmi = nmi.astype(float)
    inp = inp.astype(float)

    nmi_infl, nmi_d2, inp_d1 = extract_all_signals(K, nmi, inp, k_species, sigmas)
    all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

    if len(nmi_infl) < 9:
        return {
            "seed": seed_label,
            "status": "FAILED",
            "reason": f"too few NMI inflections ({len(nmi_infl)} < 9)",
        }

    positions = np.array([np.log(x[0]) for x in nmi_infl])

    transitions = detect_inp_transitions(K, inp, k_species, sigmas)
    L_star, L_diag = discover_L_elbow(positions)
    h_ISJ, m, m_diag = compute_m_isj(positions, n_sigma)

    if m is None:
        return {
            "seed": seed_label,
            "status": "FAILED",
            "reason": "ISJ bandwidth computation failed",
            "m_diagnostics": m_diag,
        }

    discovered, centers_K, refine_diag = discover_centers_and_refine(
        all_signals, positions, L_star, m, k_species,
    )

    result: Dict[str, Any] = {
        "seed": seed_label,
        "status": "OK",
        "discovered": discovered,
        "L_star": L_star,
        "m": round(m, 4),
        "h_ISJ": round(h_ISJ, 6),
        "n_sigma": n_sigma,
        "centers_K": centers_K,
        "n_inflections": len(nmi_infl),
        "n_inp_transitions": len(transitions),
        "diagnostics": {
            "L_selection": L_diag,
            "bandwidth": m_diag,
            "refinement": refine_diag,
        },
    }

    if oracle_K is not None:
        errors: Dict[str, Optional[float]] = {}
        go = True
        failed_levels: List[str] = []
        for level in ["order", "family", "genus", "species"]:
            if level in oracle_K and discovered.get(level) is not None:
                err = abs(discovered[level] - oracle_K[level]) / oracle_K[level] * 100
                errors[level] = round(err, 2)
                if level != "species" and err > go_threshold:
                    go = False
                    failed_levels.append(level)
            else:
                errors[level] = None
        result["errors"] = errors
        result["go"] = "GO" if go else "NO-GO"
        result["failed_levels"] = failed_levels

    return result


# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MSDA v10 Staircase + Analysis -- 224px array job (one seed per task).",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--array-index", type=int,
        help="SLURM array task index (0-4), maps to seed in [42,123,456,789,2024].",
    )
    group.add_argument(
        "--seed", type=int,
        help="Direct seed override (for local testing).",
    )
    parser.add_argument(
        "--embeddings", type=str, default=EMBEDDINGS_PATH,
        help="Path to 224px CLS embeddings NPY file.",
    )
    parser.add_argument(
        "--output-dir", type=str, default=OUTPUT_DIR,
        help="Directory for MSDA JSON output.",
    )
    parser.add_argument(
        "--staircase-dir", type=str, default=STAIRCASE_DIR,
        help="Directory for staircase NPZ files.",
    )
    parser.add_argument(
        "--rankme", type=int, default=RANKME_224PX_KNOWN,
        help=f"Known RankMe value to skip recomputation (default: {RANKME_224PX_KNOWN}).",
    )
    parser.add_argument(
        "--no-rankme-skip", action="store_true",
        help="Force RankMe recomputation even if --rankme is set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve seed
    if args.array_index is not None:
        if args.array_index < 0 or args.array_index >= len(SEEDS):
            print(
                f"ERROR: --array-index must be 0..{len(SEEDS)-1}, got {args.array_index}",
                file=sys.stderr,
            )
            sys.exit(1)
        seed = SEEDS[args.array_index]
    else:
        seed = args.seed

    output_dir = Path(args.output_dir)
    staircase_dir = Path(args.staircase_dir)

    # Check KDEpy
    if not HAS_KDEPY:
        print("ERROR: KDEpy is required. Install with: pip install KDEpy", file=sys.stderr)
        sys.exit(1)

    print("=" * 72, flush=True)
    print("MSDA v10 -- 224px Resolution Control (Array Job)", flush=True)
    print("=" * 72, flush=True)
    print(f"Seed:          {seed}", flush=True)
    print(f"Date:          {datetime.now().isoformat()}", flush=True)
    print(f"Embeddings:    {args.embeddings}", flush=True)
    print(f"Staircase dir: {staircase_dir}", flush=True)
    print(f"Output dir:    {output_dir}", flush=True)
    print(f"Oracle K:      {ORACLE_K}", flush=True)
    print(f"RankMe known:  {args.rankme} (skip={'yes' if not args.no_rankme_skip else 'no'})", flush=True)
    print("=" * 72, flush=True)

    # Load embeddings
    print(f"\nLoading embeddings from {args.embeddings}...", flush=True)
    t_load = time.time()
    embeddings = np.load(args.embeddings, mmap_mode="r")
    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"  Shape: {embeddings.shape}, dtype: {embeddings.dtype}", flush=True)
    print(f"  Memory: {embeddings.nbytes / 1e9:.2f} GB", flush=True)
    print(f"  Load time: {time.time() - t_load:.1f}s", flush=True)

    rankme_known = None if args.no_rankme_skip else args.rankme

    # --- Step 1: Generate staircase ---
    npz_path, K_species, rankme_val = generate_staircase(
        embeddings=embeddings,
        seed=seed,
        output_dir=output_dir,
        staircase_dir=staircase_dir,
        rankme_known=rankme_known,
    )

    # --- Step 2: Run MSDA v10 ---
    print("\n" + "=" * 64, flush=True)
    print("MSDA v10 -- Algorithm 1 (Data-Driven)", flush=True)
    print("=" * 64, flush=True)
    print(f"  K_species: {K_species}", flush=True)
    print(f"  RankMe:    {rankme_val:.1f}", flush=True)
    print(f"  Sigmas:    {MSDA_SIGMAS}", flush=True)
    print(f"  n_sigma:   {MSDA_N_SIGMA}", flush=True)
    print(f"  GO thresh: <{MSDA_GO_THRESHOLD}% on O/F/G", flush=True)

    data = np.load(npz_path)
    K_arr = data["K"]
    nmi_arr = data["nmi"]
    inp_arr = data["inp"]

    t_msda = time.time()
    result = run_msda_v10(
        K=K_arr,
        nmi=nmi_arr,
        inp=inp_arr,
        k_species=K_species,
        seed_label=seed,
        sigmas=MSDA_SIGMAS,
        n_sigma=MSDA_N_SIGMA,
        oracle_K=ORACLE_K,
        go_threshold=MSDA_GO_THRESHOLD,
    )
    print(f"  MSDA time: {time.time() - t_msda:.1f}s", flush=True)

    # Print summary
    if result.get("status") == "OK":
        disc = result["discovered"]
        print(f"\n  L* = {result['L_star']}, m = {result['m']:.3f}", flush=True)
        print(
            f"  Discovered: O={disc['order']}, F={disc['family']}, "
            f"G={disc['genus']}, S={disc['species']}",
            flush=True,
        )
        if "errors" in result:
            errs = result["errors"]
            print(
                f"  Errors: O={errs.get('order','?'):.1f}%, "
                f"F={errs.get('family','?'):.1f}%, "
                f"G={errs.get('genus','?'):.1f}%  -> {result.get('go','?')}",
                flush=True,
            )
    else:
        print(f"\n  FAILED: {result.get('reason', 'unknown')}", flush=True)

    # Save per-seed JSON
    json_path = output_dir / f"msda_224px_seed{seed}.json"
    output_doc = {
        "method": "MSDA_v10",
        "dataset": "fish_224px",
        "description": (
            "MSDA v10 on 224px CLS embeddings (resolution control experiment). "
            "Staircase generated with MiniBatch K-Means, 300 log-spaced K values."
        ),
        "paper": (
            "Emergent Hierarchical Taxonomy in Self-Supervised Vision Transformer "
            "Embeddings: Evidence at the Scale of Thousands of Fish Species"
        ),
        "date": datetime.now().isoformat(),
        "seed": seed,
        "embeddings": args.embeddings,
        "staircase_npz": str(npz_path),
        "parameters": {
            "k_species": K_species,
            "rankme": rankme_val,
            "n_sigma": MSDA_N_SIGMA,
            "sigmas": MSDA_SIGMAS,
            "go_threshold": MSDA_GO_THRESHOLD,
            "n_log_candidates": N_LOG_CANDIDATES,
            "k_min": K_MIN,
        },
        "oracle_K": ORACLE_K,
        "result": result,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(output_doc, f, indent=2, default=str)
    print(f"\nResult saved: {json_path}", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
