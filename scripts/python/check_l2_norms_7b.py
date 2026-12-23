#!/usr/bin/env python3
"""Quick check of L2 norm deviations in 7B 768px SPP shards."""
import numpy as np
from pathlib import Path

base = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings/dinov3_7b_ssl_v2.4_768px_spp")

features = ["cls_embeddings", "mean_pooled", "gram768", "gram2048"]
worst_dev = 0.0

for shard_id in range(20):
    shard_dir = base / f"shard_{shard_id}"
    for feat in features:
        arr = np.load(shard_dir / f"{feat}.npy")
        norms = np.linalg.norm(arr, axis=1)
        devs = np.abs(norms - 1.0)
        max_dev = devs.max()
        n_bad_001 = (devs > 0.001).sum()
        n_bad_01 = (devs > 0.01).sum()
        n_bad_1 = (devs > 0.1).sum()
        if max_dev > worst_dev:
            worst_dev = max_dev
        if n_bad_001 > 0:
            print(f"shard_{shard_id}/{feat}: max_dev={max_dev:.6f}, "
                  f">0.001: {n_bad_001}, >0.01: {n_bad_01}, >0.1: {n_bad_1}, "
                  f"mean_norm={norms.mean():.6f}")

print(f"\nWorst deviation across all shards: {worst_dev:.6f}")
print(f"Suggested tolerance: {worst_dev * 1.5:.4f}")
