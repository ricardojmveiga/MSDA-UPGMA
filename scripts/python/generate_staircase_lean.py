#!/usr/bin/env python3
"""
Lean Staircase Generator for MSDA v9-full Validation
=====================================================

Generates K-means staircase data (K, NMI, INP arrays) for multiple seeds.
Stripped-down version of hadak_v10_0_1_clean_grid.py - skips disc, score,
composite gradients, and level detection. Only produces what MSDA v9-full needs.

Output: NPZ files with K, nmi, inp arrays (same format as V10.0.1 staircases).

Usage:
    python3 scripts/generate_staircase_lean.py --seed 100
    python3 scripts/generate_staircase_lean.py --seed 100 --n-candidates 200

For SLURM array jobs:
    python3 scripts/generate_staircase_lean.py --seed $SLURM_ARRAY_TASK_ID

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import numpy as np
import json
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional

from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score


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
                       "/00_embeddings/hadak_v10_0_1_results/multiseed"),
}


# ============================================================
# CORE FUNCTIONS
# ============================================================

def compute_rankme(embeddings: np.ndarray, subsample: int = 50000, seed: int = 42) -> float:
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


def compute_inp(labels_fine: np.ndarray, labels_coarse: np.ndarray) -> float:
    """Inter-Level Nesting Purity (INP)."""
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


def generate_k_candidates(K_species: int, n_log: int = 300, K_min: int = 5) -> List[int]:
    """Generate purely log-spaced K candidates (clean grid, no oracle injection)."""
    log_K = np.logspace(np.log10(K_min), np.log10(K_species - 1), n_log)
    candidates = sorted(set(int(round(k)) for k in log_K if K_min <= int(round(k)) < K_species))
    return candidates


def generate_lean_staircase(
    embeddings: np.ndarray,
    seed: int = 42,
    n_log_candidates: int = 300,
    K_min: int = 5,
    verbose: bool = True,
) -> dict:
    """
    Generate lean staircase: only K, NMI, INP arrays.

    This is the stripped-down version of the full HADAK pipeline.
    Skips: disc, xi_bidi, score, composite_grad, level detection.
    """
    t_total = time.time()

    print(f"=" * 60, flush=True)
    print(f"LEAN STAIRCASE GENERATOR", flush=True)
    print(f"  Seed: {seed}", flush=True)
    print(f"  Date: {datetime.now().isoformat()}", flush=True)
    print(f"=" * 60, flush=True)

    # Stage 0: RankMe
    t0 = time.time()
    rankme = compute_rankme(embeddings, seed=42)  # RankMe always uses seed=42 for consistency
    K_species = max(10, int(round(rankme)))
    print(f"\nRankMe = {rankme:.1f} → K_species = {K_species}", flush=True)
    print(f"  Time: {time.time() - t0:.1f}s", flush=True)

    # Stage 1: Species clustering (anchor)
    t0 = time.time()
    species_labels, _ = run_kmeans(embeddings, K_species, random_state=seed)
    if species_labels is None:
        return {"error": "species_kmeans_failed", "seed": seed}
    print(f"\nSpecies clustering: K_actual={len(np.unique(species_labels))}", flush=True)
    print(f"  Time: {time.time() - t0:.1f}s", flush=True)

    # Stage 2: Generate K candidates
    candidates = generate_k_candidates(K_species, n_log=n_log_candidates, K_min=K_min)
    print(f"\nK candidates: {len(candidates)} (range [{candidates[0]}, {candidates[-1]}])", flush=True)

    # Stage 3: Evaluate each K - ONLY compute K-means, NMI, INP
    print(f"\nEvaluating {len(candidates)} K values...", flush=True)
    t0 = time.time()

    K_arr = []
    nmi_arr = []
    inp_arr = []

    for i, K in enumerate(candidates):
        t_k = time.time()

        labels_K, _ = run_kmeans(embeddings, K, random_state=seed)
        if labels_K is None:
            continue

        # NMI
        nmi_val = float(normalized_mutual_info_score(
            species_labels, labels_K, average_method="arithmetic"
        ))

        # INP
        inp_val = compute_inp(species_labels, labels_K)

        K_arr.append(K)
        nmi_arr.append(nmi_val)
        inp_arr.append(inp_val)

        elapsed_k = time.time() - t_k

        if verbose and (i % 20 == 0 or i == len(candidates) - 1):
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
    print(f"  Total time: {elapsed_total:.1f}s ({elapsed_total/3600:.2f}h)", flush=True)

    return {
        "seed": seed,
        "K": np.array(K_arr, dtype=np.float64),
        "nmi": np.array(nmi_arr, dtype=np.float64),
        "inp": np.array(inp_arr, dtype=np.float64),
        "K_species": K_species,
        "rankme": rankme,
        "n_candidates": len(candidates),
        "n_valid": len(K_arr),
        "timing": {
            "stage3_s": elapsed_stage3,
            "total_s": elapsed_total,
            "total_h": elapsed_total / 3600,
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Lean Staircase Generator for MSDA v9-full Validation",
    )
    parser.add_argument("--embeddings", type=str, default=str(DEFAULT_PATHS["embeddings"]))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_PATHS["output_dir"]))
    parser.add_argument("--seed", type=int, required=True, help="K-means random seed")
    parser.add_argument("--n-candidates", type=int, default=300, help="Number of log-spaced K candidates")
    parser.add_argument("--k-min", type=int, default=5)

    args = parser.parse_args()

    # Load embeddings
    print(f"Loading embeddings from {args.embeddings}...", flush=True)
    t_load = time.time()
    embeddings = np.load(args.embeddings, mmap_mode="r")
    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"  Shape: {embeddings.shape}, dtype: {embeddings.dtype}", flush=True)
    print(f"  Memory: {embeddings.nbytes / 1e9:.2f} GB", flush=True)
    print(f"  Load time: {time.time() - t_load:.1f}s", flush=True)

    # Generate staircase
    result = generate_lean_staircase(
        embeddings,
        seed=args.seed,
        n_log_candidates=args.n_candidates,
        K_min=args.k_min,
        verbose=True,
    )

    if "error" in result:
        print(f"\nFATAL ERROR: {result['error']}", flush=True)
        sys.exit(1)

    # Save NPZ (same format as V10.0.1 staircases - K, nmi, inp)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_file = output_dir / f"staircase_seed{args.seed}.npz"
    np.savez_compressed(
        npz_file,
        K=result["K"],
        nmi=result["nmi"],
        inp=result["inp"],
    )
    print(f"\nStaircase saved to: {npz_file}", flush=True)

    # Save metadata JSON
    meta_file = output_dir / f"staircase_seed{args.seed}_meta.json"
    meta = {
        "seed": args.seed,
        "K_species": result["K_species"],
        "rankme": result["rankme"],
        "n_candidates": result["n_candidates"],
        "n_valid": result["n_valid"],
        "K_range": [int(result["K"].min()), int(result["K"].max())],
        "timing": result["timing"],
        "date": datetime.now().isoformat(),
        "embeddings": args.embeddings,
    }
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved to: {meta_file}", flush=True)

    print(f"\nDone. Total time: {result['timing']['total_h']:.2f}h", flush=True)


if __name__ == "__main__":
    main()
