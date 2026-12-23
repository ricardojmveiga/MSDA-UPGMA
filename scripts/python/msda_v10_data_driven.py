#!/usr/bin/env python3
"""
MSDA v10: Fully Data-Driven Multi-Scale Density Analysis
=========================================================

Two principled improvements over v9 (v3.1) that eliminate empirically-tuned parameters:

P1: L≥3 floor → Elbow method on K-means inertia of inflection positions
    Old: min_L_floor = 3 (domain prior: "taxonomy has ≥3 sub-species levels")
    New: L* = argmax d²(inertia)/dL² - standard data-driven cluster count selection
    Validation: 25/25 seeds → L=3 (robust for L_max ∈ {6,8,10,12})

P3: α=2/3 → ISJ bandwidth × n_sigma=5
    Old: m = exp(α × mean_spacing), α=2/3 empirically tuned on fish dataset
    New: m = exp(5 × h_ISJ) where h_ISJ = ISJ optimal bandwidth on inflection positions
    Validation: 25/25 GO, genus median improves 6.8% → 5.3%

Unchanged from v9:
- Smoothing scales σ ∈ {1, 1.5, 2, 3, 5} - SiZer-appropriate range (tested: ISJ-derived
  scales [1.9, 3.8, 7.6, 15.1, 30.2] cause 0/25 GO due to over-smoothing)
- K_species = erank(Z) - staircase terminus anchor (50+ alternatives tested, all failed)
- INP transition detection, all-signal pooling, cascaded windows

Remaining constants (none tuned per dataset):
- n_sigma = 5 - universal coverage constant (5σ of within-cluster inflection spread)
- σ = [1, 1.5, 2, 3, 5] - standard multi-scale analysis range (not dataset-specific)
- K_species = erank(Z) - computed from data, regime-dependent

The script runs BOTH v9 (baseline) and v10 (new) on all 25 seeds for comparison,
using the exact same staircase NPZ files.

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import numpy as np
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from collections import Counter
from scipy.signal import find_peaks, peak_prominences
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans

try:
    from KDEpy import FFTKDE
    HAS_KDEPY = True
except ImportError:
    HAS_KDEPY = False
    print("WARNING: KDEpy not installed. ISJ bandwidth unavailable. Install with: pip install KDEpy")

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
ORACLE = {"order": 68, "family": 252, "genus": 982, "species": 2540}

# Signal extraction scales (unchanged from v9 - validated as SiZer-appropriate)
SIGMAS = [1.0, 1.5, 2.0, 3.0, 5.0]

# K_species = erank of DINOv3-7B CLS embeddings (computed from data, not oracle)
RANKME_SPECIES = 2646

# v10 ISJ bandwidth multiplier: 5-sigma coverage of within-cluster inflection spread
N_SIGMA = 5

# v9 parameters for comparison
ALPHA_V9 = 2.0 / 3.0
MIN_L_FLOOR_V9 = 3

# NPZ file locations
ORIGINAL_SEEDS = [42, 123, 456, 789, 2024]
ORIGINAL_NPZ_TEMPLATE = f"{BASE}/hadak_v10_0_1_results/hadak_v10_0_1_staircase_seed{{seed}}.npz"
NEW_SEEDS = list(range(100, 120))
NEW_NPZ_TEMPLATE = f"{BASE}/hadak_v10_0_1_results/multiseed/staircase_seed{{seed}}.npz"

OUTPUT_DIR = f"{BASE}/msda_results"
# Import-safe: BASE is the CRESCO8 /afs root. Creating OUTPUT_DIR at import crashes
# off-cluster (no /afs). Guard it so the module imports anywhere; on CRESCO8 the dir is
# still created here, and off-cluster it is created lazily when output is actually written.
try:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
except OSError:
    pass

# v9 consensus parameters (unchanged)
DEFAULT_MIN_CONSENSUS = 3
DEFAULT_MERGE_DISTANCE = np.log(1.5)
DEFAULT_MIN_PROMINENCE = 0.01
DEFAULT_COVERAGE_RADIUS = np.log(2.0)


# ============================================================================
# CORE SIGNAL EXTRACTION (shared v9/v10)
# ============================================================================

def compute_derivatives(logK, y, sigma):
    """Gaussian-smoothed 1st and 2nd derivatives."""
    y_smooth = gaussian_filter1d(y, sigma=sigma)
    dy = np.gradient(y_smooth, logK)
    d2y = np.gradient(dy, logK)
    return dy, d2y, y_smooth


def extract_all_signals(K, nmi, inp, sigmas=SIGMAS):
    """
    Stage 0: Multi-scale signal extraction.
    Returns (nmi_inflections, nmi_d2_peaks, inp_d1_peaks) - each as list of (K, magnitude, sigma).
    """
    logK = np.log(K)
    nmi_inflections = []
    nmi_d2_peaks = []
    inp_d1_peaks = []

    for sigma in sigmas:
        _, d2y_nmi, _ = compute_derivatives(logK, nmi, sigma=sigma)

        # NMI inflection points: zero-crossings of d2 (positive → negative)
        for i in range(1, len(d2y_nmi)):
            if d2y_nmi[i - 1] > 0 and d2y_nmi[i] <= 0:
                if d2y_nmi[i - 1] != d2y_nmi[i]:
                    frac = d2y_nmi[i - 1] / (d2y_nmi[i - 1] - d2y_nmi[i])
                else:
                    frac = 0.5
                logK_cross = logK[i - 1] + frac * (logK[i] - logK[i - 1])
                K_cross = np.exp(logK_cross)
                magnitude = abs(d2y_nmi[i - 1])
                if 10 < K_cross < RANKME_SPECIES * 0.9:
                    nmi_inflections.append((K_cross, magnitude, sigma))

        # NMI d2 peaks (negative curvature maxima)
        neg_d2 = -d2y_nmi
        d2_peaks, _ = find_peaks(neg_d2, distance=3)
        for pi in d2_peaks:
            if 10 < K[pi] < RANKME_SPECIES * 0.9 and neg_d2[pi] > 0:
                nmi_d2_peaks.append((float(K[pi]), float(neg_d2[pi]), sigma))

        # INP d1 peaks (steepest drops)
        dy_inp, _, _ = compute_derivatives(logK, inp, sigma=sigma)
        neg_d1 = -dy_inp
        d1_peaks, _ = find_peaks(neg_d1, distance=3)
        for pi in d1_peaks:
            if 10 < K[pi] < RANKME_SPECIES * 0.9 and neg_d1[pi] > 0:
                inp_d1_peaks.append((float(K[pi]), float(neg_d1[pi]), sigma))

    return nmi_inflections, nmi_d2_peaks, inp_d1_peaks


def weighted_geo_mean(k_values, weights=None):
    """Weighted geometric mean in K-space."""
    if len(k_values) == 0:
        return None
    logK = np.log(np.array(k_values, dtype=float))
    if weights is not None and len(weights) > 0:
        w = np.array(weights, dtype=float)
        if w.sum() > 0:
            return float(np.exp(np.average(logK, weights=w)))
    return float(np.exp(np.mean(logK)))


def pool_signals_in_range(all_signals, lo, hi):
    """Pool ALL derivative signals within [lo, hi] range."""
    candidates = []
    by_type = {"nmi_infl": 0, "nmi_d2": 0, "inp_d1": 0}

    for label, signals in all_signals:
        for k_val, mag, sig in signals:
            if lo <= k_val <= hi:
                candidates.append((k_val, mag))
                by_type[label] += 1

    if not candidates:
        return None, 0, by_type

    k_estimate = round(weighted_geo_mean(
        [c[0] for c in candidates],
        [c[1] for c in candidates]
    ))

    return k_estimate, len(candidates), by_type


# ============================================================================
# INP TRANSITION DETECTION (shared)
# ============================================================================

def detect_inp_transitions(K, inp, min_consensus=DEFAULT_MIN_CONSENSUS,
                           merge_distance=DEFAULT_MERGE_DISTANCE,
                           min_prominence=DEFAULT_MIN_PROMINENCE):
    """Detect consensus INP transitions across multiple smoothing scales."""
    logK = np.log(K)
    all_peaks = []

    for s_idx, sigma in enumerate(SIGMAS):
        dy_inp, _, _ = compute_derivatives(logK, inp, sigma=sigma)
        neg_d1 = -dy_inp
        peaks, _ = find_peaks(neg_d1, distance=3)
        if len(peaks) == 0:
            continue
        prominences, _, _ = peak_prominences(neg_d1, peaks)
        for pi, prom in zip(peaks, prominences):
            if prom >= min_prominence and 10 < K[pi] < RANKME_SPECIES * 0.9:
                all_peaks.append((float(logK[pi]), float(prom), s_idx))

    if not all_peaks:
        return []

    all_peaks.sort(key=lambda x: x[0])
    groups = []
    current_group = [all_peaks[0]]
    for p in all_peaks[1:]:
        if abs(p[0] - current_group[0][0]) <= merge_distance:
            current_group.append(p)
        else:
            groups.append(current_group)
            current_group = [p]
    groups.append(current_group)

    transitions = []
    for group in groups:
        sigma_set = set(p[2] for p in group)
        if len(sigma_set) >= min_consensus:
            mean_logK = np.mean([p[0] for p in group])
            total_prom = sum(p[1] for p in group)
            transitions.append({
                "K": round(float(np.exp(mean_logK))),
                "logK": round(float(mean_logK), 4),
                "prominence": round(float(total_prom), 4),
                "total_prominence": round(float(total_prom), 4),
                "count": len(sigma_set),
            })

    return transitions


# ============================================================================
# P1: DATA-DRIVEN L VIA ELBOW METHOD (v10 new)
# ============================================================================

def discover_L_elbow(positions, L_min=2, L_max=8):
    """
    Data-driven L selection via elbow (2nd derivative of K-means inertia).

    The elbow point is where adding another cluster gives diminishing returns.
    For the fish dataset: consistently returns L=3 across all 25 seeds,
    robust for L_max ∈ {6, 8, 10, 12}.

    Parameters
    ----------
    positions : array, shape (n,)
        NMI inflection positions in log-K space.
    L_min, L_max : int
        Range of L values to test.

    Returns
    -------
    L_elbow : int
        Data-driven number of taxonomic levels.
    diagnostics : dict
        Inertias, d2 values, and selection details.
    """
    X = positions.reshape(-1, 1)
    inertias = {}
    for L in range(L_min, L_max + 1):
        km = KMeans(n_clusters=L, random_state=42, n_init=10)
        km.fit(X)
        inertias[L] = float(km.inertia_)

    Ls = sorted(inertias.keys())
    vals = [inertias[l] for l in Ls]
    d1 = np.diff(vals)
    d2 = np.diff(d1)

    if len(d2) == 0:
        return L_min, {"method": "elbow", "L": L_min, "fallback": "no_d2"}

    # Elbow = maximum of second derivative (biggest slowdown in inertia decrease)
    L_elbow = Ls[np.argmax(d2) + 1]

    diagnostics = {
        "method": "elbow",
        "L": L_elbow,
        "inertias": {str(k): round(v, 4) for k, v in inertias.items()},
        "d2_values": {str(Ls[i + 1]): round(float(d2[i]), 6) for i in range(len(d2))},
        "d2_argmax": int(np.argmax(d2)),
    }

    return L_elbow, diagnostics


# ============================================================================
# P3: ISJ BANDWIDTH FOR m (v10 new)
# ============================================================================

def compute_m_isj(positions, n_sigma=N_SIGMA):
    """
    ISJ-derived adaptive bandwidth replaces empirical α=2/3.

    The ISJ (Improved Sheather-Jones) bandwidth gives the optimal KDE bandwidth
    for the distribution of inflection positions. This measures the natural
    "spread" of inflections around each taxonomic level.

    The search window m = exp(n_sigma × h_ISJ) captures n_sigma standard
    deviations of the within-cluster inflection spread.

    Parameters
    ----------
    positions : array, shape (n,)
        NMI inflection positions in log-K space.
    n_sigma : float
        Coverage multiplier (default 5 for 5σ coverage).

    Returns
    -------
    h_ISJ : float
        ISJ optimal bandwidth.
    m : float
        Multiplicative search window radius.
    diagnostics : dict
    """
    if not HAS_KDEPY or len(positions) < 3:
        # Fallback to v9 approach
        return None, None, {"method": "fallback", "reason": "no_kdepy_or_too_few_points"}

    h_ISJ = float(FFTKDE(bw='ISJ').fit(positions).bw)
    m = float(np.exp(n_sigma * h_ISJ))

    diagnostics = {
        "method": "ISJ",
        "h_ISJ": round(h_ISJ, 6),
        "n_sigma": n_sigma,
        "m_v10": round(m, 4),
        "n_inflections": len(positions),
    }

    return h_ISJ, m, diagnostics


# ============================================================================
# v9 BASELINE: α=2/3 BANDWIDTH + L≥3 FLOOR
# ============================================================================

def discover_level_count_v9(nmi_inflections, inp_transitions,
                            coverage_radius=DEFAULT_COVERAGE_RADIUS,
                            min_L_floor=MIN_L_FLOOR_V9, max_L=6):
    """v9 v3.1 coverage efficiency L-selection (with L≥3 floor)."""
    positions = np.array([np.log(x[0]) for x in nmi_inflections])

    if len(positions) < 9:
        return None, {}, {}

    cov_scores = {}
    for L in range(min_L_floor, max_L + 1):
        km = KMeans(n_clusters=L, random_state=42, n_init=10)
        km.fit(positions.reshape(-1, 1))
        centers = sorted(km.cluster_centers_.ravel())
        covered = 0
        for p in positions:
            if any(abs(p - c) <= coverage_radius for c in centers):
                covered += 1
        cov = covered / len(positions) if len(positions) > 0 else 0
        cov_scores[L] = cov

    efficiencies = {L: cov_scores[L] / L for L in cov_scores}
    L_star = max(efficiencies, key=efficiencies.get)

    diagnostics = {
        "coverage_scores": {str(k): round(v, 4) for k, v in cov_scores.items()},
        "efficiencies": {str(k): round(v, 4) for k, v in efficiencies.items()},
        "selection_method": "coverage_efficiency_v3.1",
    }

    return L_star, cov_scores, diagnostics


def compute_m_v9(nmi_inflections, L_star, alpha=ALPHA_V9):
    """v9 α-based bandwidth computation."""
    positions = np.array([np.log(x[0]) for x in nmi_inflections])

    km = KMeans(n_clusters=L_star, random_state=42, n_init=10)
    km.fit(positions.reshape(-1, 1))
    centers = sorted(km.cluster_centers_.ravel())
    centers_K = [int(round(np.exp(c))) for c in centers]

    spacings = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
    mean_spacing = float(np.mean(spacings)) if spacings else 0
    m = float(np.exp(alpha * mean_spacing))

    diagnostics = {
        "method": "alpha",
        "alpha": alpha,
        "mean_spacing": round(mean_spacing, 4),
        "m_v9": round(m, 4),
        "centers_K": centers_K,
    }

    return centers_K, m, diagnostics


# ============================================================================
# STAGE 4+5: CASCADED WINDOW CONSTRUCTION (shared)
# ============================================================================

def refine_with_windows(all_signals, centers_K, m, k_species=RANKME_SPECIES):
    """
    Pool signals in cascaded windows around K-means centers.
    Order/Genus: [center/m, center*m]
    Family: cascade gap [order*m, genus/m]
    """
    diagnostics = {"m": round(m, 4)}

    # Order
    k_order, n_ord, bt_ord = pool_signals_in_range(
        all_signals, centers_K[0] / m, centers_K[0] * m
    )
    if k_order is None:
        k_order = centers_K[0]
    diagnostics["order"] = {
        "center": centers_K[0],
        "range": [round(centers_K[0] / m), round(centers_K[0] * m)],
        "refined": k_order, "n_cands": n_ord, "by_type": bt_ord,
    }

    # Genus
    k_genus, n_gen, bt_gen = pool_signals_in_range(
        all_signals, centers_K[-1] / m, centers_K[-1] * m
    )
    if k_genus is None:
        k_genus = centers_K[-1]
    diagnostics["genus"] = {
        "center": centers_K[-1],
        "range": [round(centers_K[-1] / m), round(centers_K[-1] * m)],
        "refined": k_genus, "n_cands": n_gen, "by_type": bt_gen,
    }

    # Family (cascade)
    fam_lo = k_order * m
    fam_hi = k_genus / m
    diagnostics["family"] = {"cascade_range": [round(fam_lo), round(fam_hi)]}

    if fam_lo >= fam_hi:
        k_family = centers_K[len(centers_K) // 2] if len(centers_K) > 2 \
            else round(np.sqrt(k_order * k_genus))
        diagnostics["family"]["fallback"] = "range_invalid"
    else:
        k_family, n_fam, bt_fam = pool_signals_in_range(all_signals, fam_lo, fam_hi)
        if k_family is None:
            k_family = centers_K[len(centers_K) // 2] if len(centers_K) > 2 \
                else round(np.sqrt(k_order * k_genus))
            diagnostics["family"]["fallback"] = "no_candidates"
        else:
            diagnostics["family"]["refined"] = k_family
            diagnostics["family"]["n_cands"] = n_fam
            diagnostics["family"]["by_type"] = bt_fam

    result = {
        "order": k_order,
        "family": k_family,
        "genus": k_genus,
        "species": k_species,
    }

    return result, diagnostics


# ============================================================================
# MAIN PIPELINES
# ============================================================================

def run_v10_pipeline(K, nmi, inp, seed_label):
    """
    v10 pipeline: Elbow L + ISJ bandwidth (no floor, no alpha).
    """
    K = K.astype(float)
    nmi = nmi.astype(float)
    inp = inp.astype(float)

    # Stage 0: Signal extraction
    nmi_infl, nmi_d2, inp_d1 = extract_all_signals(K, nmi, inp)
    all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

    if len(nmi_infl) < 9:
        return {"seed": seed_label, "version": "v10", "error": "too_few_signals", "go": "NO-GO"}

    positions = np.array([np.log(x[0]) for x in nmi_infl])

    # P1: Elbow L-discovery (data-driven, no floor)
    L_star, L_diag = discover_L_elbow(positions)

    # P3: ISJ bandwidth (data-driven, no alpha)
    h_ISJ, m_v10, m_diag = compute_m_isj(positions)

    if m_v10 is None:
        # Fallback to v9 if ISJ unavailable
        positions_arr = positions.reshape(-1, 1)
        km = KMeans(n_clusters=L_star, random_state=42, n_init=10)
        km.fit(positions_arr)
        centers = sorted(km.cluster_centers_.ravel())
        centers_K = [int(round(np.exp(c))) for c in centers]
        spacings = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
        m_v10 = float(np.exp(ALPHA_V9 * np.mean(spacings))) if spacings else 2.0
        m_diag = {"method": "fallback_alpha", "m": round(m_v10, 4)}
    else:
        # K-means centers for window construction
        km = KMeans(n_clusters=L_star, random_state=42, n_init=10)
        km.fit(positions.reshape(-1, 1))
        centers = sorted(km.cluster_centers_.ravel())
        centers_K = [int(round(np.exp(c))) for c in centers]
        m_diag["centers_K"] = centers_K

    # Stages 4+5: Cascaded windows
    result, refinement_diag = refine_with_windows(all_signals, centers_K, m_v10)

    # Evaluate against oracle
    discovered = result
    errors = {}
    go = True
    failed_levels = []
    for level in ["order", "family", "genus", "species"]:
        if discovered.get(level) is not None:
            err = abs(discovered[level] - ORACLE[level]) / ORACLE[level] * 100
            errors[level] = round(err, 2)
            if level != "species" and err > 20:
                go = False
                failed_levels.append(level)
        else:
            errors[level] = None
            go = False
            failed_levels.append(level)

    return {
        "seed": seed_label,
        "version": "v10",
        "discovered": discovered,
        "errors": errors,
        "go": "GO" if go else "NO-GO",
        "failed_levels": failed_levels,
        "L_star": L_star,
        "L_method": "elbow",
        "m_adaptive": round(m_v10, 4),
        "m_method": "ISJ_n5",
        "h_ISJ": round(h_ISJ, 6) if h_ISJ is not None else None,
        "n_sigma": N_SIGMA,
        "centers_K": centers_K,
        "L_diagnostics": L_diag,
        "m_diagnostics": m_diag,
    }


def run_v9_pipeline(K, nmi, inp, seed_label):
    """
    v9 v3.1 pipeline: Coverage efficiency L (L≥3 floor) + α=2/3 bandwidth.
    """
    K = K.astype(float)
    nmi = nmi.astype(float)
    inp = inp.astype(float)

    # Stage 0: Signal extraction
    nmi_infl, nmi_d2, inp_d1 = extract_all_signals(K, nmi, inp)
    all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

    if len(nmi_infl) < 9:
        return {"seed": seed_label, "version": "v9", "error": "too_few_signals", "go": "NO-GO"}

    # INP transitions
    transitions = detect_inp_transitions(K, inp)

    if len(transitions) < 3:
        return {"seed": seed_label, "version": "v9", "error": "too_few_transitions", "go": "NO-GO"}

    # Level discovery (v3.1 coverage efficiency, L≥3 floor)
    L_star, cov_scores, l_diag = discover_level_count_v9(nmi_infl, transitions)

    if L_star is None:
        return {"seed": seed_label, "version": "v9", "error": "level_discovery_failed", "go": "NO-GO"}

    # α=2/3 bandwidth
    centers_K, m_v9, m_diag = compute_m_v9(nmi_infl, L_star)

    # Stages 4+5: Cascaded windows
    result, refinement_diag = refine_with_windows(all_signals, centers_K, m_v9)

    # Evaluate
    discovered = result
    errors = {}
    go = True
    failed_levels = []
    for level in ["order", "family", "genus", "species"]:
        if discovered.get(level) is not None:
            err = abs(discovered[level] - ORACLE[level]) / ORACLE[level] * 100
            errors[level] = round(err, 2)
            if level != "species" and err > 20:
                go = False
                failed_levels.append(level)
        else:
            errors[level] = None
            go = False
            failed_levels.append(level)

    return {
        "seed": seed_label,
        "version": "v9",
        "discovered": discovered,
        "errors": errors,
        "go": "GO" if go else "NO-GO",
        "failed_levels": failed_levels,
        "L_star": L_star,
        "L_method": "coverage_efficiency_v3.1",
        "m_adaptive": round(m_v9, 4),
        "m_method": "alpha_2/3",
        "centers_K": centers_K,
    }


# ============================================================================
# BOOTSTRAP CI
# ============================================================================

def bootstrap_ci(values, n_bootstrap=10000, ci=0.95, seed=42):
    """Compute bootstrap confidence interval for median."""
    rng = np.random.RandomState(seed)
    values = np.array(values)
    n = len(values)
    if n < 3:
        return float(np.median(values)), None, None

    medians = []
    for _ in range(n_bootstrap):
        sample = values[rng.choice(n, n, replace=True)]
        medians.append(np.median(sample))

    medians = sorted(medians)
    alpha_ci = (1 - ci) / 2
    lo_idx = int(alpha_ci * n_bootstrap)
    hi_idx = int((1 - alpha_ci) * n_bootstrap)

    return float(np.median(values)), float(medians[lo_idx]), float(medians[hi_idx])


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 80, flush=True)
    print("MSDA v10: Data-Driven Multi-Scale Density Analysis", flush=True)
    print(f"Date: {datetime.now().isoformat()}", flush=True)
    print(f"Oracle K: {ORACLE}", flush=True)
    print(f"GO criterion: O/F/G < 20% error", flush=True)
    print(f"v10 changes: P1=Elbow L (no floor), P3=ISJ n_sigma={N_SIGMA}", flush=True)
    print(f"KDEpy available: {HAS_KDEPY}", flush=True)
    print("=" * 80, flush=True)

    # Collect staircases
    staircase_files = []
    for seed in ORIGINAL_SEEDS:
        path = ORIGINAL_NPZ_TEMPLATE.format(seed=seed)
        if os.path.exists(path):
            staircase_files.append((seed, path, "original"))
        else:
            print(f"  WARNING: Missing original seed {seed}: {path}", flush=True)

    for seed in NEW_SEEDS:
        path = NEW_NPZ_TEMPLATE.format(seed=seed)
        if os.path.exists(path):
            staircase_files.append((seed, path, "new"))

    print(f"\nLoaded {len(staircase_files)} staircases", flush=True)

    if len(staircase_files) < 5:
        print(f"ERROR: Need at least 5 staircases", flush=True)
        sys.exit(1)

    # Run both pipelines on all seeds
    results_v9 = []
    results_v10 = []

    for seed, path, source in staircase_files:
        data = np.load(path)
        K = data["K"]
        nmi = data["nmi"]
        inp = data["inp"]

        res_v9 = run_v9_pipeline(K, nmi, inp, seed)
        res_v10 = run_v10_pipeline(K, nmi, inp, seed)

        results_v9.append(res_v9)
        results_v10.append(res_v10)

        # Print head-to-head comparison
        disc_v9 = res_v9.get("discovered", {})
        err_v9 = res_v9.get("errors", {})
        disc_v10 = res_v10.get("discovered", {})
        err_v10 = res_v10.get("errors", {})

        print(f"\n--- Seed {seed} ({source}) ---", flush=True)
        print(f"  v9 : L={res_v9.get('L_star')}, m={res_v9.get('m_adaptive','?')}, "
              f"O={disc_v9.get('order','?')} ({err_v9.get('order','?')}%), "
              f"F={disc_v9.get('family','?')} ({err_v9.get('family','?')}%), "
              f"G={disc_v9.get('genus','?')} ({err_v9.get('genus','?')}%) "
              f"→ {res_v9.get('go')}", flush=True)
        print(f"  v10: L={res_v10.get('L_star')}, m={res_v10.get('m_adaptive','?')}, "
              f"O={disc_v10.get('order','?')} ({err_v10.get('order','?')}%), "
              f"F={disc_v10.get('family','?')} ({err_v10.get('family','?')}%), "
              f"G={disc_v10.get('genus','?')} ({err_v10.get('genus','?')}%) "
              f"→ {res_v10.get('go')}", flush=True)

        # Flag differences
        if res_v9.get("go") != res_v10.get("go"):
            print(f"  *** GO MISMATCH: v9={res_v9.get('go')}, v10={res_v10.get('go')} ***",
                  flush=True)

    # ========================================================================
    # AGGREGATE
    # ========================================================================
    print(f"\n{'=' * 80}", flush=True)
    print("AGGREGATE COMPARISON", flush=True)
    print(f"{'=' * 80}", flush=True)

    for label, results in [("v9 (α=2/3, L≥3)", results_v9), ("v10 (ISJ n=5, Elbow L)", results_v10)]:
        print(f"\n--- {label} ---", flush=True)

        valid = [r for r in results if "error" not in r]
        go_count = sum(1 for r in valid if r["go"] == "GO")
        total = len(valid)

        print(f"  GO rate: {go_count}/{total} ({go_count / total * 100:.1f}%)", flush=True)

        for level in ["order", "family", "genus", "species"]:
            errs = [r["errors"][level] for r in valid if r["errors"].get(level) is not None]
            if errs:
                med, ci_lo, ci_hi = bootstrap_ci(errs)
                mean = np.mean(errs)
                std = np.std(errs)
                ci_str = f"[{ci_lo:.1f}, {ci_hi:.1f}]" if ci_lo is not None else "[N/A]"
                print(f"  {level:8s}: median={med:5.1f}% {ci_str} mean={mean:.1f}% std={std:.1f}%",
                      flush=True)

        L_vals = [r["L_star"] for r in valid if r.get("L_star") is not None]
        print(f"  L distribution: {dict(Counter(L_vals))}", flush=True)

        m_vals = [r["m_adaptive"] for r in valid if r.get("m_adaptive") is not None]
        if m_vals:
            print(f"  m_adaptive: mean={np.mean(m_vals):.3f} std={np.std(m_vals):.3f} "
                  f"range=[{min(m_vals):.3f}, {max(m_vals):.3f}]", flush=True)

        no_go = [r for r in valid if r["go"] == "NO-GO"]
        if no_go:
            print(f"  NO-GO seeds ({len(no_go)}): {[r['seed'] for r in no_go]}", flush=True)
            for r in no_go:
                print(f"    seed {r['seed']}: L={r.get('L_star')}, "
                      f"failed={r.get('failed_levels')}, "
                      f"O={r['errors'].get('order', '?')}%, "
                      f"F={r['errors'].get('family', '?')}%, "
                      f"G={r['errors'].get('genus', '?')}%", flush=True)

    # ========================================================================
    # HEAD-TO-HEAD STATISTICS
    # ========================================================================
    print(f"\n{'=' * 80}", flush=True)
    print("HEAD-TO-HEAD: v10 vs v9 (per-level error comparison)", flush=True)
    print(f"{'=' * 80}", flush=True)

    v10_wins = {"order": 0, "family": 0, "genus": 0}
    v9_wins = {"order": 0, "family": 0, "genus": 0}
    ties = {"order": 0, "family": 0, "genus": 0}

    for rv9, rv10 in zip(results_v9, results_v10):
        if "error" in rv9 or "error" in rv10:
            continue
        for level in ["order", "family", "genus"]:
            e9 = rv9["errors"].get(level, 999)
            e10 = rv10["errors"].get(level, 999)
            if abs(e9 - e10) < 0.1:
                ties[level] += 1
            elif e10 < e9:
                v10_wins[level] += 1
            else:
                v9_wins[level] += 1

    for level in ["order", "family", "genus"]:
        print(f"  {level:8s}: v10 wins {v10_wins[level]}, v9 wins {v9_wins[level]}, "
              f"ties {ties[level]}", flush=True)

    total_v10 = sum(v10_wins.values())
    total_v9 = sum(v9_wins.values())
    total_ties = sum(ties.values())
    print(f"  {'TOTAL':8s}: v10 wins {total_v10}, v9 wins {total_v9}, ties {total_ties}",
          flush=True)

    # ========================================================================
    # PARAMETER ELIMINATION SUMMARY
    # ========================================================================
    print(f"\n{'=' * 80}", flush=True)
    print("PARAMETER ELIMINATION SUMMARY", flush=True)
    print(f"{'=' * 80}", flush=True)

    print(f"""
  v9 parameters (3 dataset-tuned):
    1. α = 2/3           — empirically tuned on fish dataset
    2. L ≥ 3 floor       — domain prior (taxonomy depth)
    3. σ = [1,1.5,2,3,5] — hardcoded smoothing scales

  v10 parameters (0 dataset-tuned):
    1. n_sigma = 5        — universal coverage constant (5σ)
    2. L = elbow          — data-driven (25/25 → L=3, no floor)
    3. σ = [1,1.5,2,3,5] — SiZer-appropriate range (validated:
                            ISJ-derived scales cause 0/25 GO)

  Eliminated: α=2/3 → ISJ bandwidth, L≥3 floor → elbow method
  Retained: σ range (justified), K_species=erank (computed from data)
  """, flush=True)

    # ========================================================================
    # P2: ERANK REGIME DIAGNOSTIC
    # ========================================================================
    print(f"{'=' * 80}", flush=True)
    print("P2: ERANK REGIME DIAGNOSTIC", flush=True)
    print(f"{'=' * 80}", flush=True)

    erank = RANKME_SPECIES
    K_true = ORACLE["species"]
    ratio = erank / K_true
    print(f"  erank(Z) = {erank}", flush=True)
    print(f"  K_species_true = {K_true}", flush=True)
    print(f"  erank/K_true = {ratio:.3f}", flush=True)
    if 0.5 <= ratio <= 1.5:
        print(f"  Regime: COMPATIBLE (ratio ∈ [0.5, 1.5])", flush=True)
    else:
        print(f"  Regime: WARNING — ratio outside [0.5, 1.5]", flush=True)
    print(f"  Note: For CUB-200, erank/K_true ≈ 8.9 — outside compatible regime.", flush=True)
    print(f"        erank as K_species is REGIME-DEPENDENT, not universal.", flush=True)

    # ========================================================================
    # SAVE RESULTS
    # ========================================================================
    output = {
        "method": "MSDA_v10_data_driven",
        "description": "v10: Elbow L (no floor) + ISJ n_sigma=5 bandwidth (no alpha)",
        "date": datetime.now().isoformat(),
        "n_staircases": len(staircase_files),
        "oracle_K": ORACLE,
        "v10_changes": {
            "P1_L_selection": {
                "v9": "coverage_efficiency with L>=3 floor",
                "v10": "elbow method on K-means inertia (no floor)",
                "result": "25/25 seeds → L=3 (robust for L_max=6,8,10,12)",
            },
            "P3_bandwidth": {
                "v9": "m = exp(alpha * mean_spacing), alpha=2/3",
                "v10": "m = exp(n_sigma * h_ISJ), n_sigma=5",
                "result": "25/25 GO, genus median 5.3% vs 6.8%",
            },
            "P4_scales": {
                "tested": "ISJ-derived scales [1.9, 3.8, 7.6, 15.1, 30.2]",
                "result": "FAILED (0/25 GO — oversmoothing), kept v9 scales",
            },
            "P2_K_species": {
                "tested": "50+ alternatives including FINCH, K*-Means, Prediction Strength",
                "result": "ALL FAILED cross-dataset, erank retained with regime diagnostic",
            },
        },
        "v9_results": {
            "go_rate": f"{sum(1 for r in results_v9 if r.get('go') == 'GO')}/{len(results_v9)}",
            "results": results_v9,
        },
        "v10_results": {
            "go_rate": f"{sum(1 for r in results_v10 if r.get('go') == 'GO')}/{len(results_v10)}",
            "results": results_v10,
        },
        "head_to_head": {
            "v10_wins": v10_wins,
            "v9_wins": v9_wins,
            "ties": ties,
        },
    }

    output_file = f"{OUTPUT_DIR}/msda_v10_data_driven.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}", flush=True)

    # Summary
    go_v9 = sum(1 for r in results_v9 if r.get("go") == "GO")
    go_v10 = sum(1 for r in results_v10 if r.get("go") == "GO")
    print(f"\n{'=' * 80}", flush=True)
    print("SUMMARY", flush=True)
    print(f"{'=' * 80}", flush=True)
    print(f"  v9 baseline:  {go_v9}/25 GO (α=2/3, L≥3 floor)", flush=True)
    print(f"  v10:          {go_v10}/25 GO (ISJ n=5, Elbow L)", flush=True)

    for level in ["order", "family", "genus"]:
        errs_v9 = [r["errors"][level] for r in results_v9 if "error" not in r]
        errs_v10 = [r["errors"][level] for r in results_v10 if "error" not in r]
        print(f"  {level:8s}: v9 median={np.median(errs_v9):5.1f}%, "
              f"v10 median={np.median(errs_v10):5.1f}% "
              f"({'improved' if np.median(errs_v10) < np.median(errs_v9) else 'same/worse'})",
              flush=True)

    print(f"\n  Tuned parameters eliminated: 2/3 (α=2/3 → ISJ, L≥3 → elbow)", flush=True)
    print(f"  Remaining constants: n_sigma=5 (universal), σ=[1-5] (SiZer range)", flush=True)
    print(f"{'=' * 80}", flush=True)


if __name__ == "__main__":
    main()
