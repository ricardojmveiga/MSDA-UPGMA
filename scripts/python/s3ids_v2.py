#!/usr/bin/env python3
# ============================================================================
# S3IDS v2 - Scale-Space Intrinsic Dimension Staircase, matmul kNN
# ============================================================================
# v1 used FAISS IndexFlatIP which is single-threaded on this install (~77 pts/s).
# v2 replaces FAISS with numpy matmul + np.argpartition which uses MKL/OpenBLAS
# threads and achieves ~2579 pts/s - 34× faster, bit-exact results.
#
# Pipeline identical to v1:
#   1. Build kNN distances + indices once at k_max (matmul-based)
#   2. For each scale k ∈ {2, 4, 8, ..., k_max}:
#      a. Gride local ID per point from r_1 / r_k distance ratio
#      b. kNN-graph connected-component count
#
# Author: R. J. M. Veiga
# ============================================================================
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np

_FORBIDDEN = ("ORACLE_K", "K_SPECIES", "K_GENUS", "K_FAMILY",
              "K_ORDER", "K_CLASS", "K_PHYLUM")
for _n in _FORBIDDEN:
    assert _n not in globals(), f"algorithmic script must not define {_n}"


SCALE_GRID = [2, 4, 8, 16, 32, 64, 128, 256,
              512, 1024, 2048, 4096, 8192, 16384]


def log(m): print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)


def l2n(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


# ----------------------------------------------------------------------------
# matmul-based kNN: blocks of queries × full database; argpartition per block.
# Peak RAM per block: N_Q_chunk × N_db × 4 bytes (similarity matrix).
# ----------------------------------------------------------------------------
def matmul_knn(Xn: np.ndarray, k: int, chunk_size: int = 5000) -> tuple:
    """
    Xn: (N, d) L2-normalized float32.
    k : number of neighbors to return (including self at rank 0).
    Returns (dist (N, k) float32, idx (N, k) int64); dist = 1 - cos_sim.
    """
    N, d = Xn.shape
    dist_all = np.empty((N, k), dtype=np.float32)
    knn_idx  = np.empty((N, k), dtype=np.int64)

    t0 = time.time()
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        Q = Xn[start:end]
        # (chunk, d) @ (d, N)  →  (chunk, N) similarity
        sim = Q @ Xn.T
        # top-k indices (largest similarity)
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        # sort within top-k
        rows = np.arange(sim.shape[0])[:, None]
        vals = sim[rows, idx]
        order = np.argsort(-vals, axis=1)
        I = idx[rows, order]
        D = vals[rows, order]
        dist_all[start:end] = (1.0 - D).astype(np.float32)
        knn_idx[start:end]  = I.astype(np.int64)
        if end == chunk_size or end % (chunk_size * 10) == 0 or end == N:
            elapsed = time.time() - t0
            rate = end / max(elapsed, 1e-6)
            eta  = (N - end) / max(rate, 1e-6)
            log(f"    matmul kNN [{start}:{end}] / {N}  "
                f"({rate:.0f} pts/s, ETA {eta/60:.1f} min)")
    np.maximum(dist_all, 0.0, out=dist_all)
    return dist_all, knn_idx


# ----------------------------------------------------------------------------
def cc_at_scale(knn_idx: np.ndarray, k: int) -> int:
    """Number of connected components of the symmetrized k-NN graph."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    N = knn_idx.shape[0]
    rows = np.repeat(np.arange(N), k)
    cols = knn_idx[:, 1:k + 1].reshape(-1)   # drop self at index 0
    data = np.ones_like(rows, dtype=np.int8)
    G = csr_matrix((data, (rows, cols)), shape=(N, N))
    G = G + G.T
    n_cc, _ = connected_components(G, directed=False)
    return int(n_cc)


# ----------------------------------------------------------------------------
def process_scale(dist_all: np.ndarray, knn_idx: np.ndarray,
                  k: int, ckpt_dir: Path, dataset: str) -> Dict:
    ck_path = ckpt_dir / f"scale_k{k:05d}_{dataset}.json"
    if ck_path.exists():
        with ck_path.open() as f:
            return json.load(f)

    log(f"  -- scale k = {k} --")
    t0 = time.time()

    r1 = dist_all[:, 1]
    r2 = dist_all[:, k]
    valid = (r1 > 1e-12) & (r2 > 1e-12) & (r2 >= r1)
    mu = r2[valid] / r1[valid]
    mu = np.clip(mu, 1.0 + 1e-12, None)
    id_per_point = 1.0 / np.log(mu)
    id_mle = float(len(mu) / np.sum(np.log(mu)))
    id_median = float(np.median(id_per_point))
    id_iqr_lo = float(np.quantile(id_per_point, 0.25))
    id_iqr_hi = float(np.quantile(id_per_point, 0.75))

    log(f"    Gride ID: MLE={id_mle:.3f}  median={id_median:.3f}  "
        f"IQR=[{id_iqr_lo:.2f}, {id_iqr_hi:.2f}]  n_valid={valid.sum()}")

    if k <= 2048:
        n_cc = cc_at_scale(knn_idx, k)
        log(f"    n_connected_components(kNN_k={k}) = {n_cc}")
    else:
        n_cc = -1   # skip for huge k
        log(f"    skipping CC (k={k} > 2048)")

    out = {
        "k": int(k),
        "id_mle": id_mle,
        "id_median": id_median,
        "id_iqr_lo": id_iqr_lo,
        "id_iqr_hi": id_iqr_hi,
        "n_valid": int(valid.sum()),
        "n_connected_components": int(n_cc),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with ck_path.open("w") as f:
        json.dump(out, f, indent=2)
    return out


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--dataset", required=True, choices=["fish"])
    ap.add_argument("--k-max", type=int, default=1024)
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log(f"S3IDS v2 (matmul kNN): {args.dataset}")
    log(f"OMP={os.environ.get('OMP_NUM_THREADS','?')} "
        f"MKL={os.environ.get('MKL_NUM_THREADS','?')} "
        f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS','?')}")

    # scales within k_max
    scales = [k for k in SCALE_GRID if k <= args.k_max]
    k_max = max(scales)
    log(f"  scales: {scales}  (k_max={k_max})")

    # load + normalize
    log(f"Loading {args.embeddings}")
    X = np.load(args.embeddings, mmap_mode=None).astype(np.float32)
    log(f"  shape = {X.shape}")
    Xn = l2n(X)
    del X

    # kNN build (or resume from cache)
    knn_cache = ckpt_dir / f"knn_matmul_{args.dataset}_km{k_max}.npz"
    if knn_cache.exists():
        log(f"  kNN cache found, loading {knn_cache.name}")
        z = np.load(knn_cache)
        dist_all = z["dist"]
        knn_idx  = z["idx"]
    else:
        log(f"  matmul kNN (N={Xn.shape[0]}, k_max={k_max}, chunk={args.chunk_size})")
        dist_all, knn_idx = matmul_knn(Xn, k_max + 1, chunk_size=args.chunk_size)
        np.savez(knn_cache, dist=dist_all, idx=knn_idx)
        log(f"  saved {knn_cache.name}  "
            f"({dist_all.nbytes / 1e9:.2f} GB dist, "
            f"{knn_idx.nbytes / 1e9:.2f} GB idx)")

    # process each scale
    summary = [process_scale(dist_all, knn_idx, k, ckpt_dir, args.dataset)
               for k in scales]

    out = output_dir / f"s3ids_v2_{args.dataset}_km{k_max}.json"
    with out.open("w") as f:
        json.dump({
            "dataset": args.dataset,
            "k_max": k_max,
            "scales": scales,
            "results": summary,
            "date": datetime.now().isoformat(),
        }, f, indent=2)
    log(f"Wrote {out}")

    # Compact summary at end
    log("")
    log("========================== SUMMARY ==========================")
    log(f"{'k':>6} {'CC':>6} {'ID_MLE':>8} {'ID_median':>10}")
    for r in summary:
        log(f"{r['k']:>6} {r['n_connected_components']:>6} "
            f"{r['id_mle']:>8.3f} {r['id_median']:>10.3f}")


if __name__ == "__main__":
    main()
