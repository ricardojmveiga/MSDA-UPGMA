#!/usr/bin/env python3
"""
Benchmark numpy.matmul vs FAISS for kNN on L2-normalized vectors.
Goal: confirm that MKL/OpenBLAS-parallel matmul is much faster than
the apparently single-threaded FAISS IndexFlatIP on this cluster.

Configuration: N_DB = 50,000, N_Q = 5,000, d = 4096, k = 1024.
"""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime

import numpy as np


def log(m): print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)


def matmul_knn(db: np.ndarray, qry: np.ndarray, k: int):
    """db: (N_db, d)  qry: (N_q, d). Both L2-normalized. Returns (D, I)."""
    # full similarity matrix: (N_q, N_db)
    t0 = time.time()
    sim = qry @ db.T          # (N_q, N_db)  - BLAS GEMM
    t_matmul = time.time() - t0

    t0 = time.time()
    # argpartition: top-k unsorted
    idx = np.argpartition(-sim, k, axis=1)[:, :k]
    # gather and sort within top-k
    rows = np.arange(sim.shape[0])[:, None]
    vals = sim[rows, idx]
    order = np.argsort(-vals, axis=1)
    I = idx[rows, order]
    D = vals[rows, order]
    t_topk = time.time() - t0
    return D, I, t_matmul, t_topk


def main():
    EMB = ("<CRESCO8_ROOT>/PFS/ltmp/"
           "C5_EVALUATION/00_embeddings/"
           "dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy")
    N_DB = 50_000
    N_Q  = 5_000
    k    = 1024
    seed = 42

    log(f"OMP={os.environ.get('OMP_NUM_THREADS','?')}  "
        f"MKL={os.environ.get('MKL_NUM_THREADS','?')}  "
        f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS','?')}")
    log(f"cpu_count = {os.cpu_count()}")

    # Report the actual BLAS threads numpy will use
    try:
        from numpy import show_config
        log("numpy.show_config()  (key block):")
        show_config()
    except Exception:
        pass

    log(f"Loading embeddings ...")
    X = np.load(EMB, mmap_mode="r")
    rng = np.random.RandomState(seed)
    idx = rng.choice(X.shape[0], N_DB + N_Q, replace=False)
    idx.sort()
    X_sub = np.asarray(X[idx], dtype=np.float32)
    X_sub /= np.maximum(np.linalg.norm(X_sub, axis=1, keepdims=True), 1e-12)
    db  = X_sub[:N_DB]
    qry = X_sub[N_DB:N_DB + N_Q]
    log(f"  db={db.shape}  qry={qry.shape}")

    # ---- numpy matmul kNN ----
    log("numpy matmul kNN ...")
    for trial in range(2):   # first trial is warmup
        D, I, t_mm, t_tk = matmul_knn(db, qry, k)
        pts = N_Q / (t_mm + t_tk)
        log(f"  trial {trial}: matmul {t_mm:.2f}s  top-k {t_tk:.2f}s  "
            f"pts/s={pts:.0f}  expected_391k={391000/pts:.0f}s "
            f"expected_500k={500000/pts:.0f}s")

    # ---- FAISS (baseline to confirm earlier finding) ----
    log("FAISS IndexFlatIP kNN for comparison ...")
    import faiss
    faiss.omp_set_num_threads(128)
    log(f"  faiss.omp_get_max_threads() = {faiss.omp_get_max_threads()}")
    idx_faiss = faiss.IndexFlatIP(db.shape[1])
    idx_faiss.add(db)
    _ = idx_faiss.search(qry[:100], 16)         # warmup
    t0 = time.time()
    Df, If = idx_faiss.search(qry, k)
    dt_faiss = time.time() - t0
    pts_faiss = N_Q / dt_faiss
    log(f"  FAISS: t={dt_faiss:.2f}s  pts/s={pts_faiss:.0f}  "
        f"expected_391k={391000/pts_faiss:.0f}s")

    # ---- consistency check ----
    # Top-1 ids should match (up to floating round)
    agree_at_1 = float((I[:, 0] == If[:, 0]).mean())
    agree_at_16 = float(np.mean([
        len(set(I[i, :16]) & set(If[i, :16])) / 16 for i in range(500)
    ]))
    log(f"  agreement top-1 = {agree_at_1:.4f}  top-16 overlap = {agree_at_16:.4f}")


if __name__ == "__main__":
    main()
