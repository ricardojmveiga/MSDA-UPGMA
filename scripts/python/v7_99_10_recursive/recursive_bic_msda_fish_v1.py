#!/usr/bin/env python3
"""
Constrained Recursive MSDA with BIC penalty (Fish oracle, v1).

Motivation: earlier recursive MSDA (job <JOB>) over-subdivided 54% of
singleton genera because it used only a single local-inertia signal. This
version replaces the second-derivative-of-inertia detector with Bayesian
Information Criterion: we keep K=1 (single species in genus) UNLESS the
log-likelihood improvement from K>1 exceeds the BIC penalty.

The within-genus probe showed median NMI=0.363 (partial signal).
Expected outcome: K̂_species_total on Fish ≈ 1500-2000 (oracle 2540) - a
25-40% undercount, but with HIGH precision (no false-positive subdivisions).

Protocol (per genus subcluster):
  1. Load X_local (images in this genus subcluster)
  2. If n_local < N_MIN → K=1 (skip, insufficient data)
  3. Local PCA to adaptive dim = min(50, n-1, local_erank)
  4. For K in {1, 2, ..., K_max}:
       a. K=1: inertia = Σ‖x - mean‖²
       b. K>1: KMeans.inertia_
       c. BIC(K) = -2 log L(K) + K · D_eff · log(n_local)
  5. K̂ = argmin BIC
  6. Flag: OK | UNDER (K_hat=1 but n_local>=50 suspicious) | OVER (K_hat > 0.5·erank)

Runs on Fish (391K images, 982 oracle genera). Output: per-genus BIC-K̂,
total K̂_species, NMI against oracle species at chosen K̂, breakdown by
genus size.

Run profile: CPU partition, sequential-BLAS (OPENBLAS=64,
OMP=1, MKL=1), venv_pytorch29_xpu.

Author: Ricardo J. M. Veiga (NOVA-LINCS @ UAlg)
"""

import os
import sys
import time
import json
from collections import defaultdict
import numpy as np

# Pre-registered constants (frozen before the run)
N_MIN_FOR_BIC   = 10     # below this, return K=1
K_LOCAL_CAP     = 50
PCA_MAX_DIM     = 50     # cap local PCA for BIC tractability
K_GRID_MAX_LEN  = 15
SEED            = 42
UNDER_N_THRESH  = 50     # UNDER flag if K_hat=1 AND n_local >= this
OVER_FACTOR     = 0.5    # OVER flag if K_hat > this × local_erank

CLS_PATH = ("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
            "00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy")
GENUS_GT = ("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
            "data/ground_truth/ground_truth_genus.npy")
SPECIES_GT = ("<CRESCO8_ROOT>/PFS/ltmp/"
              "C5_EVALUATION/data/ground_truth/ground_truth_species.npy")
OUT_DIR = ("<CRESCO8_ROOT>/PFS/ltmp/Ensemble_Fishes/"
           "msda_results_v7_99_10_recursive")
OUT = os.path.join(OUT_DIR, "recursive_bic_msda_fish_v1.json")


def local_erank(X, center=True):
    """Exponentiated entropy of normalized singular values."""
    X = np.asarray(X, dtype=np.float32)
    if X.shape[0] < 2 or X.shape[1] < 2:
        return 0.0
    if center:
        X = X - X.mean(0, keepdims=True)
    try:
        s = np.linalg.svd(X, compute_uv=False)
    except np.linalg.LinAlgError:
        return 0.0
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    H = -np.sum(p * np.log(p + 1e-30))
    return float(np.exp(H))


def bic_for_k(X, K, seed=SEED):
    """
    BIC for K-means (spherical Gaussian cluster model).
    X: (n, D) features (should be PCA-reduced for tractable penalty).
    Returns (BIC, inertia).
    Convention: lower BIC = better.
    """
    from sklearn.cluster import KMeans
    n, D = X.shape
    if K == 1:
        inertia = float(np.sum((X - X.mean(0)) ** 2))
    else:
        km = KMeans(n_clusters=K, n_init=3, max_iter=100,
                    random_state=seed, tol=1e-3).fit(X)
        inertia = float(km.inertia_)
    # Avoid log(0); floor inertia to a tiny positive
    inertia = max(inertia, 1e-12)
    # Spherical-Gaussian log-lik (up to additive constants common across K):
    # log L(K) = -n/2 · [ log(inertia / (n D)) + 1 + log 2π ]  summed over n points
    # BIC = -2 log L + K · (D + 1) · log n
    sigma2 = inertia / (n * D)
    if sigma2 <= 0:
        return float('inf'), inertia
    log_lik = -0.5 * n * (D * (np.log(2.0 * np.pi * sigma2) + 1.0))
    k_params = K * (D + 1)  # K means in D dims + K weights (approximately)
    bic = -2.0 * log_lik + k_params * np.log(n)
    return float(bic), inertia


def process_genus(X_local, true_species=None, seed=SEED):
    """
    Run BIC-constrained K-selection on a single genus subcluster.
    Returns dict with K_hat, BIC curve, flags, and NMI if true_species given.
    """
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score as nmi_fn
    from sklearn.metrics import adjusted_rand_score as ari_fn

    n = X_local.shape[0]
    # Tiny subclusters: skip, K=1
    if n < N_MIN_FOR_BIC:
        return {"n": int(n), "K_hat": 1, "flag": "SKIP",
                "reason": f"n<{N_MIN_FOR_BIC}", "bic_curve": None,
                "nmi_at_Khat": None, "ari_at_Khat": None,
                "local_erank": 0.0}

    erank = local_erank(X_local, center=True)
    K_max = int(min(erank if erank > 0 else 2, n // 5, K_LOCAL_CAP))
    K_max = max(2, K_max)  # allow K=2 minimum for search

    # Local PCA to tractable dim for BIC penalty
    D_target = int(min(PCA_MAX_DIM, n - 1, 4096, max(2, K_max + 2)))
    if D_target < 1:
        return {"n": int(n), "K_hat": 1, "flag": "SKIP",
                "reason": "D_target<1", "bic_curve": None,
                "nmi_at_Khat": None, "ari_at_Khat": None,
                "local_erank": erank}
    pca = PCA(n_components=D_target, svd_solver="randomized",
              random_state=seed)
    X_pca = pca.fit_transform(X_local.astype(np.float32))

    # BIC curve across K=1..K_max
    K_candidates = [1] + list(range(2, K_max + 1))
    if len(K_candidates) > K_GRID_MAX_LEN + 1:
        # log-space sample to limit compute; always include K=1
        log_k = np.linspace(np.log(2), np.log(K_max), K_GRID_MAX_LEN)
        K_candidates = [1] + sorted(set(int(round(np.exp(x))) for x in log_k))
    bic_curve = {}
    for K in K_candidates:
        try:
            bic, inertia = bic_for_k(X_pca, K, seed=seed)
        except Exception:
            bic = float('inf')
        bic_curve[K] = float(bic)

    # Pick argmin BIC
    K_hat = min(bic_curve, key=bic_curve.get)
    # Flag
    if K_hat == 1 and n >= UNDER_N_THRESH:
        flag = "UNDER"
    elif K_hat >= 5 and K_hat > OVER_FACTOR * max(erank, 1.0):
        flag = "OVER"
    else:
        flag = "OK"

    # Optional: K-Means at K_hat, compute NMI/ARI vs oracle species
    nmi_val = None; ari_val = None
    if true_species is not None and K_hat >= 2:
        km = KMeans(n_clusters=K_hat, n_init=3, max_iter=100,
                    random_state=seed, tol=1e-3).fit(X_pca)
        labels = km.labels_
        valid = true_species >= 0
        if valid.sum() >= 2:
            nmi_val = float(nmi_fn(true_species[valid], labels[valid]))
            ari_val = float(ari_fn(true_species[valid], labels[valid]))

    return {"n": int(n), "K_hat": int(K_hat), "flag": flag,
            "reason": None, "local_erank": erank, "D_target": D_target,
            "bic_curve": {str(k): round(v, 3) for k, v in bic_curve.items()},
            "nmi_at_Khat": nmi_val, "ari_at_Khat": ari_val}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 78, flush=True)
    print("Constrained Recursive MSDA with BIC — Fish oracle v1", flush=True)
    print("=" * 78, flush=True)

    # Load
    print("Loading data ...", flush=True)
    t0 = time.time()
    Z = np.load(CLS_PATH, mmap_mode="r")
    gt_genus = np.load(GENUS_GT)
    gt_species = np.load(SPECIES_GT)
    print(f"  Z {Z.shape} loaded mmap in {time.time()-t0:.1f}s", flush=True)

    # Build per-genus index map
    genus_to_idx = defaultdict(list)
    for i, g in enumerate(gt_genus):
        if g >= 0:
            genus_to_idx[int(g)].append(i)
    print(f"  {len(genus_to_idx)} oracle genera", flush=True)

    # Count true K_species per genus (for validation)
    genus_to_true_K = {}
    for g, idxs in genus_to_idx.items():
        sp = gt_species[idxs]
        genus_to_true_K[g] = int(len(np.unique(sp[sp >= 0])))

    # Process each genus
    print(f"\nProcessing {len(genus_to_idx)} genera ...", flush=True)
    t0 = time.time()
    results = []
    K_hat_sum = 0
    for k, (g, idxs) in enumerate(sorted(genus_to_idx.items())):
        X_local = np.array(Z[idxs], dtype=np.float32, order="C")
        true_species_local = gt_species[idxs]
        r = process_genus(X_local, true_species=true_species_local, seed=SEED)
        r["genus_id"] = g
        r["K_true"] = genus_to_true_K[g]
        K_hat_sum += r["K_hat"]
        results.append(r)
        if (k + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"  {k+1}/{len(genus_to_idx)}  K_hat_sum={K_hat_sum}  "
                  f"elapsed={elapsed:.0f}s  ({elapsed/(k+1)*1000:.0f}ms/genus)",
                  flush=True)
    print(f"\n  Done in {time.time()-t0:.1f}s", flush=True)

    # Aggregate
    n_total_genera = len(results)
    oracle_K_species_total = sum(r["K_true"] for r in results)

    print("\n" + "=" * 78, flush=True)
    print("AGGREGATE RESULTS", flush=True)
    print("=" * 78, flush=True)
    print(f"Oracle K_species total (ground truth): {oracle_K_species_total}",
          flush=True)
    print(f"BIC K_hat_sum (predicted):              {K_hat_sum}", flush=True)
    print(f"  recovery ratio: {K_hat_sum / oracle_K_species_total:.3f}",
          flush=True)

    # Flag counts
    flags = defaultdict(int)
    for r in results:
        flags[r["flag"]] += 1
    print(f"\nFlag breakdown: {dict(flags)}", flush=True)

    # Per-genus-size agreement
    print("\nBy true K_species_in_genus:", flush=True)
    for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 100)]:
        matching = [r for r in results if lo <= r["K_true"] <= hi]
        if not matching:
            continue
        Khat_mean = np.mean([r["K_hat"] for r in matching])
        Kerr_med = np.median([abs(r["K_hat"] - r["K_true"]) for r in matching])
        exact_match = sum(1 for r in matching if r["K_hat"] == r["K_true"])
        n_nmi = sum(1 for r in matching if r["nmi_at_Khat"] is not None)
        nmi_mean = (np.mean([r["nmi_at_Khat"] for r in matching
                              if r["nmi_at_Khat"] is not None])
                      if n_nmi > 0 else None)
        print(f"  K_true in [{lo},{hi}]: n={len(matching)}  "
              f"mean_Khat={Khat_mean:.2f}  median_|Khat-Ktrue|={Kerr_med:.1f}  "
              f"exact={exact_match}/{len(matching)}  "
              f"mean_NMI@Khat={'%.3f' % nmi_mean if nmi_mean is not None else '—'}",
              flush=True)

    # Global NMI: combined species labels
    print("\nBuilding global species-label partition ...", flush=True)
    global_labels = np.full(len(gt_genus), -1, dtype=np.int64)
    next_id = 0
    n_reassigned = 0
    for r in results:
        g = r["genus_id"]
        idxs = genus_to_idx[g]
        K_hat = r["K_hat"]
        if K_hat == 1:
            global_labels[idxs] = next_id
            next_id += 1
        else:
            # Need per-image labels; re-run KMeans with K=K_hat at genus level
            from sklearn.decomposition import PCA
            from sklearn.cluster import KMeans
            X_loc = np.array(Z[idxs], dtype=np.float32, order="C")
            D_t = int(min(PCA_MAX_DIM, len(idxs)-1, 4096, max(2, K_hat+2)))
            pca = PCA(n_components=D_t, svd_solver="randomized", random_state=SEED)
            Xp = pca.fit_transform(X_loc)
            km = KMeans(n_clusters=K_hat, n_init=3, max_iter=100,
                        random_state=SEED).fit(Xp)
            labels = km.labels_
            for i, idx in enumerate(idxs):
                global_labels[idx] = next_id + labels[i]
            next_id += K_hat
            n_reassigned += 1

    # Global NMI vs oracle species
    from sklearn.metrics import (normalized_mutual_info_score,
                                 adjusted_rand_score)
    valid = (global_labels >= 0) & (gt_species >= 0)
    global_nmi = float(normalized_mutual_info_score(
        gt_species[valid], global_labels[valid]))
    global_ari = float(adjusted_rand_score(
        gt_species[valid], global_labels[valid]))
    n_unique_labels = int(len(np.unique(global_labels[valid])))
    print(f"  Total unique species labels assigned: {n_unique_labels}", flush=True)
    print(f"  Global NMI(BIC partition, oracle species): {global_nmi:.4f}",
          flush=True)
    print(f"  Global ARI:                                {global_ari:.4f}",
          flush=True)

    # Verdict
    print("\n" + "=" * 78, flush=True)
    undercount = 1.0 - K_hat_sum / oracle_K_species_total
    if global_nmi >= 0.70 and abs(undercount) <= 0.2:
        verdict = "STRONG_RECOVERY"
    elif global_nmi >= 0.50:
        verdict = "PARTIAL_RECOVERY"
    else:
        verdict = "CEILING_CONFIRMED"
    print(f"VERDICT: {verdict}", flush=True)
    print(f"  Global NMI = {global_nmi:.4f}  (target >= 0.70 for STRONG)", flush=True)
    print(f"  Undercount = {undercount*100:+.1f}% (K̂={K_hat_sum}, oracle={oracle_K_species_total})",
          flush=True)
    print("=" * 78, flush=True)

    out = {
        "dataset": "Fish Ensemble",
        "backbone": "DINOv3-7B CLS 512px",
        "method": "recursive_bic_msda_v1",
        "pre_registered_constants": {
            "N_MIN_FOR_BIC": N_MIN_FOR_BIC, "K_LOCAL_CAP": K_LOCAL_CAP,
            "PCA_MAX_DIM": PCA_MAX_DIM, "UNDER_N_THRESH": UNDER_N_THRESH,
            "OVER_FACTOR": OVER_FACTOR, "seed": SEED,
        },
        "n_genera": n_total_genera,
        "oracle_K_species_total": oracle_K_species_total,
        "Khat_sum": int(K_hat_sum),
        "recovery_ratio": K_hat_sum / oracle_K_species_total,
        "undercount_fraction": undercount,
        "flag_breakdown": dict(flags),
        "global_nmi_vs_oracle_species": global_nmi,
        "global_ari_vs_oracle_species": global_ari,
        "n_unique_labels_assigned": n_unique_labels,
        "verdict": verdict,
        "per_genus_results_first_50": results[:50],
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nWrote: {OUT}", flush=True)


if __name__ == "__main__":
    main()
