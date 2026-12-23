#!/usr/bin/env python3
"""
PyGenStability Subsample Feasibility Test v2

v2 fixes:
- Removed invalid `with_all_NVI` kwarg (CRASH BUG in v1)
- Added `n_workers` for CPU parallelism
- Added `result_file` to write checkpoint to output dir
- Added `with_optimal_scales=False` to skip unnecessary ttprime
- Vectorized adjacency matrix construction (lil_matrix was slow)

Tests whether Markov Stability multi-scale community detection can discover
hierarchical levels in DINOv3-7B fish embeddings on a 10K-50K subsample.

Requirements: pip install PyGenStability

Author: Ricardo J. M. Veiga
"""

import os
import sys
import json
import time
import numpy as np
from pathlib import Path

# Paths
FISH_CLS = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"
FISH_PATHS = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
OUTPUT_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/k_species_estimation"

# Oracle K values for evaluation
ORACLE_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}

# Subsample sizes to test
SUBSAMPLE_SIZES = [10000, 25000, 50000]
SEED = 42
KNN_K = 15
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8")) // 2


def build_knn_graph(embeddings, k=15):
    """Build kNN graph using FAISS."""
    import faiss

    N, d = embeddings.shape
    print(f"  Building kNN graph (N={N}, k={k})...", flush=True)
    t0 = time.time()

    emb = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(d)
    index.add(emb)

    D, I = index.search(emb, k + 1)

    elapsed = time.time() - t0
    print(f"  kNN search done in {elapsed:.1f}s", flush=True)

    return D, I


def build_sparse_adjacency(D, I, N, k):
    """Build symmetric sparse adjacency matrix from kNN results (vectorized)."""
    from scipy.sparse import coo_matrix

    print(f"  Building sparse adjacency (N={N}, k={k})...", flush=True)
    t0 = time.time()

    # Skip self-match (column 0), use columns 1..k
    neighbors = I[:, 1:k+1]  # N × k
    similarities = np.maximum(D[:, 1:k+1], 0)  # clip negatives

    # Row indices: each row i repeated k times
    rows = np.repeat(np.arange(N), k)
    cols = neighbors.ravel()
    data = similarities.ravel()

    # Symmetrize by adding both directions
    all_rows = np.concatenate([rows, cols])
    all_cols = np.concatenate([cols, rows])
    all_data = np.concatenate([data, data])

    adj = coo_matrix((all_data, (all_rows, all_cols)), shape=(N, N)).tocsr()

    # Ensure symmetry by taking maximum (handles duplicates from symmetrization)
    adj = (adj + adj.T) / 2

    elapsed = time.time() - t0
    print(f"  Adjacency built in {elapsed:.1f}s, nnz={adj.nnz}", flush=True)

    return adj


def run_pygenstability(embeddings, n_subsample, seed=42):
    """Run PyGenStability on a subsample of embeddings."""
    try:
        from pygenstability import run as pgs_run
        from importlib.metadata import version as pkg_version
        print(f"PyGenStability version: {pkg_version('PyGenStability')}", flush=True)
    except ImportError:
        print("ERROR: PyGenStability not installed.", flush=True)
        return None

    N, d = embeddings.shape
    print(f"\n{'='*60}", flush=True)
    print(f"PyGenStability: N_subsample={n_subsample}, seed={seed}", flush=True)
    print(f"{'='*60}", flush=True)

    # Subsample
    rng = np.random.RandomState(seed)
    if n_subsample < N:
        idx = rng.choice(N, n_subsample, replace=False)
        emb_sub = embeddings[idx]
    else:
        emb_sub = embeddings
        idx = np.arange(N)

    print(f"Subsample shape: {emb_sub.shape}", flush=True)

    # Build kNN graph
    D, I = build_knn_graph(emb_sub, k=KNN_K)

    # Build sparse adjacency
    N_sub = emb_sub.shape[0]
    adj = build_sparse_adjacency(D, I, N_sub, KNN_K)

    # Check connectivity
    from scipy.sparse.csgraph import connected_components
    n_components, _ = connected_components(adj, directed=False)
    print(f"  Graph has {n_components} connected component(s)", flush=True)
    if n_components > 1:
        print(f"  WARNING: Graph is disconnected ({n_components} components).", flush=True)
        print(f"  PyGenStability may fail. Consider increasing k.", flush=True)

    # Run PyGenStability
    checkpoint_path = os.path.join(OUTPUT_DIR, f"pgs_checkpoint_N{n_subsample}.pkl")
    print(f"Running Markov Stability scan (n_workers={N_WORKERS})...", flush=True)
    t0 = time.time()

    try:
        # v2 FIX: removed with_all_NVI (invalid), added n_workers, result_file
        results = pgs_run(
            adj,
            constructor="continuous_normalized",
            min_scale=-2,
            max_scale=2,
            n_scale=50,
            n_tries=20,
            method="leiden",
            with_spectral_gap=False,
            with_postprocessing=True,
            with_ttprime=False,
            with_optimal_scales=False,  # v2: skip ttprime computation
            n_workers=N_WORKERS,        # v2: use allocated CPUs
            result_file=checkpoint_path, # v2: checkpoint to output dir
        )
    except Exception as e:
        print(f"PyGenStability failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return None

    elapsed = time.time() - t0
    print(f"PyGenStability done in {elapsed:.1f}s", flush=True)

    # Extract results
    scales = results.get("scales", [])
    n_comms = results.get("number_of_communities", [])
    nvi = results.get("NVI", [])
    stability = results.get("stability", [])

    print(f"\nMarkov Time Scan Results:", flush=True)
    print(f"{'Scale':>10} {'N_comm':>8} {'NVI':>8} {'Stability':>10}", flush=True)
    print(f"{'-'*40}", flush=True)
    for i in range(len(scales)):
        s = scales[i] if i < len(scales) else "?"
        nc = n_comms[i] if i < len(n_comms) else "?"
        nv = f"{nvi[i]:.4f}" if i < len(nvi) and nvi else "?"
        st = f"{stability[i]:.4f}" if i < len(stability) and stability else "?"
        print(f"{s:>10.4f} {nc:>8} {nv:>8} {st:>10}", flush=True)

    # Find robust partitions (plateaus)
    print(f"\nRobust Partitions (plateaus in N_comm):", flush=True)
    if len(n_comms) > 2:
        plateaus = []
        for i in range(1, len(n_comms) - 1):
            if n_comms[i] == n_comms[i-1] or n_comms[i] == n_comms[i+1]:
                plateaus.append((scales[i], n_comms[i]))

        seen = set()
        unique_plateaus = []
        for scale, nc in plateaus:
            if nc not in seen:
                seen.add(nc)
                unique_plateaus.append((scale, nc))

        for scale, nc in sorted(unique_plateaus, key=lambda x: x[1]):
            closest = min(ORACLE_K.items(), key=lambda x: abs(x[1] - nc))
            error = abs(nc - closest[1]) / closest[1] * 100
            match = "MATCH" if error < 15 else ""
            print(f"  Scale={scale:.4f}, K={nc}, closest oracle: {closest[0]}={closest[1]} ({error:.1f}% error) {match}", flush=True)

    result = {
        "n_subsample": n_subsample,
        "seed": seed,
        "knn_k": KNN_K,
        "n_workers": N_WORKERS,
        "n_connected_components": int(n_components),
        "scales": [float(s) for s in scales],
        "n_communities": [int(nc) for nc in n_comms],
        "nvi": [float(n) for n in nvi] if nvi else [],
        "stability": [float(s) for s in stability] if stability else [],
        "elapsed_seconds": elapsed,
    }

    return result


def main():
    print("=" * 70, flush=True)
    print("PyGenStability Subsample Feasibility Test v2", flush=True)
    print(f"N_WORKERS = {N_WORKERS}", flush=True)
    print("=" * 70, flush=True)

    print("\nLoading fish embeddings...", flush=True)
    embeddings = np.load(FISH_CLS)
    print(f"Shape: {embeddings.shape}", flush=True)

    all_results = {}

    for n_sub in SUBSAMPLE_SIZES:
        print(f"\n{'#'*70}", flush=True)
        print(f"Testing N_subsample = {n_sub}", flush=True)
        print(f"{'#'*70}", flush=True)

        result = run_pygenstability(embeddings, n_sub, seed=SEED)
        if result is not None:
            all_results[f"N_{n_sub}"] = result

            # Save intermediate results
            output_path = os.path.join(OUTPUT_DIR, "pygenstability_subsample_results_v2.json")
            with open(output_path, 'w') as f:
                json.dump(all_results, f, indent=2)
            print(f"Intermediate results saved to: {output_path}", flush=True)
        else:
            print(f"FAILED at N={n_sub}", flush=True)
            break

    # Final save
    output_path = os.path.join(OUTPUT_DIR, "pygenstability_subsample_results_v2.json")
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFinal results saved to: {output_path}", flush=True)


if __name__ == "__main__":
    main()
