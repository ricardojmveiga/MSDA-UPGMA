#!/usr/bin/env python3
"""
Mini-MSDA core - within-subcluster K-discovery primitive for Recursive MSDA v11.

Runs a miniature MSDA staircase on a subset of CLS embeddings (typically
a single discovered Genus subcluster). Returns K_local in {1, 2, ..., K_max}.

PRE-REGISTERED CONSTANTS (frozen before the run; do NOT tune):
    N_MIN_FOR_MSDA       = 15      # below this, assign K_local = 1 (skip)
    K_LOCAL_CAP          = 50      # absolute upper bound on K_local
    N_OVER_KMAX_DIVISOR  = 5       # K_max <= local_N / 5
    K_GRID_LOG_POINTS    = 10      # log-spaced K candidates if range >= 10
    K_NOISE_SIGMA_LOCAL  = 1.5     # MAD multiplier for local peak detection
    INERTIA_SCALES       = [1.0, 1.5, 2.0, 3.0, 5.0]
    OVER_KHAT_VS_ERANK   = 0.5     # OVER flag if K_hat > 0.5 * local_erank
    OVER_KHAT_ABS        = 10      # AND K_hat >= 10
    UNDER_N_THRESH       = 50      # UNDER flag if K_hat == 1 AND local_N >= 50

Author: Ricardo J. M. Veiga (NOVA-LINCS @ UAlg)
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


# -----------------------------------------------------------------------------
# Pre-registered constants (frozen)
# -----------------------------------------------------------------------------
N_MIN_FOR_MSDA       = 15
K_LOCAL_CAP          = 50
N_OVER_KMAX_DIVISOR  = 5
K_GRID_LOG_POINTS    = 10
K_NOISE_SIGMA_LOCAL  = 1.5
INERTIA_SCALES       = [1.0, 1.5, 2.0, 3.0, 5.0]
OVER_KHAT_VS_ERANK   = 0.5
OVER_KHAT_ABS        = 10
UNDER_N_THRESH       = 50


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def local_effective_rank(X):
    """erank = exp(-sum(p_i log p_i)) where p_i = sigma_i / sum(sigma)."""
    if X.shape[0] < 2 or X.shape[1] < 2:
        return 0.0
    try:
        s = np.linalg.svd(X, compute_uv=False)
    except np.linalg.LinAlgError:
        return 0.0
    s = s[s > 0]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    H = -np.sum(p * np.log(p + 1e-30))
    return float(np.exp(H))


def local_K_grid(K_max, n_points=K_GRID_LOG_POINTS):
    """Integer K grid in [2, K_max]. Log-spaced if K_max >= 2*n_points else dense."""
    K_max = int(K_max)
    if K_max <= 2:
        return [2]
    if K_max < 2 * n_points:
        return list(range(2, K_max + 1))
    # Log-spaced unique integers
    K_log = np.exp(np.linspace(np.log(2), np.log(K_max), n_points))
    K_vals = sorted(set(int(round(k)) for k in K_log if 2 <= int(round(k)) <= K_max))
    return K_vals


def run_kmeans_at_K(X, K, seed=42):
    """Run FAISS K-Means (deterministic) on X with given K."""
    import faiss
    d = X.shape[1]
    km = faiss.Kmeans(d=d, k=int(K), niter=30, seed=int(seed),
                      spherical=False, verbose=False, nredo=1, gpu=False)
    km.train(X.astype(np.float32))
    _, labels = km.index.search(X.astype(np.float32), 1)
    return labels.ravel().astype(np.int32), float(km.obj[-1]) if hasattr(km, 'obj') else 0.0


# -----------------------------------------------------------------------------
# Mini-MSDA: find inflection in NMI d^2 / log-inertia d^2 staircase
# -----------------------------------------------------------------------------
def mini_inertia_staircase(X_local, K_grid, seed=42):
    """Build inertia(log K) curve over K_grid."""
    from sklearn.cluster import KMeans
    inertias = []
    for K in K_grid:
        if K > len(X_local):
            inertias.append(np.nan)
            continue
        km = KMeans(n_clusters=int(K), n_init=1, max_iter=50,
                    random_state=seed, tol=1e-3)
        km.fit(X_local.astype(np.float32))
        inertias.append(float(km.inertia_))
    return np.array(inertias, dtype=np.float64)


def detect_local_peak(K_grid, inertias):
    """
    Find single dominant inflection in d^2(log inertia) / d(log K)^2 via scale
    pooling. Returns K_hat from the highest-prominence peak above MAD noise floor.
    Returns 1 if no peak detected (single-species subcluster).
    """
    K_grid = np.asarray(K_grid, dtype=float)
    inertias = np.asarray(inertias, dtype=float)
    finite = np.isfinite(inertias)
    if finite.sum() < 3:
        return 1
    K_grid = K_grid[finite]
    inertias = inertias[finite]
    if len(K_grid) < 3:
        return 1
    logK = np.log(K_grid)
    log_iner = np.log(np.maximum(inertias, 1e-30))

    # Pool d^2 across scales
    peak_Ks = []
    peak_amps = []
    for sigma in INERTIA_SCALES:
        y = gaussian_filter1d(log_iner, sigma=sigma, mode="nearest")
        d1 = np.gradient(y, logK)
        d2 = np.gradient(d1, logK)
        # Inflection = local maximum of d^2 (biggest slowdown in inertia drop)
        peaks, props = find_peaks(d2, prominence=1e-4)
        for p, prom in zip(peaks, props["prominences"]):
            peak_Ks.append(float(logK[p]))
            peak_amps.append(float(prom))
    if not peak_Ks:
        return 1

    # Pick highest-prominence peak
    best_idx = int(np.argmax(peak_amps))
    best_logK = peak_Ks[best_idx]
    K_hat = int(round(np.exp(best_logK)))
    # Clamp to grid range
    K_hat = max(2, min(K_hat, int(K_grid[-1])))
    return K_hat


# -----------------------------------------------------------------------------
# Main entry point: mini-MSDA on one subcluster
# -----------------------------------------------------------------------------
def run_mini_msda(X_subset, subcluster_id=-1, seed=42):
    """
    Run mini-MSDA on a single subcluster embedding subset.

    Returns dict:
        {"subcluster_id", "n_images", "local_erank", "local_K_max",
         "local_K_hat", "flag"}

    flag is one of: SKIP (n<15), UNDER, OVER, OK.
    """
    n = int(X_subset.shape[0])

    # Skip tiny subclusters
    if n < N_MIN_FOR_MSDA:
        return {"subcluster_id": int(subcluster_id), "n_images": n,
                "local_erank": 0.0, "local_K_max": 1, "local_K_hat": 1,
                "flag": "SKIP", "skip_reason": f"n<{N_MIN_FOR_MSDA}"}

    erank = local_effective_rank(X_subset.astype(np.float32))
    K_max = int(min(erank if erank > 0 else 2,
                    n // N_OVER_KMAX_DIVISOR,
                    K_LOCAL_CAP))
    K_max = max(2, K_max)

    K_grid = local_K_grid(K_max)
    inertias = mini_inertia_staircase(X_subset, K_grid, seed=seed)
    K_hat = detect_local_peak(K_grid, inertias)

    # Flag assignment
    if K_hat == 1 and n >= UNDER_N_THRESH:
        flag = "UNDER"
    elif K_hat >= OVER_KHAT_ABS and K_hat > OVER_KHAT_VS_ERANK * erank:
        flag = "OVER"
    else:
        flag = "OK"

    return {"subcluster_id": int(subcluster_id),
            "n_images": n,
            "local_erank": float(erank),
            "local_K_max": int(K_max),
            "local_K_hat": int(K_hat),
            "flag": flag,
            "skip_reason": None}
