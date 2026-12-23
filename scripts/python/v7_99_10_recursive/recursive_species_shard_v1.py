#!/usr/bin/env python3
"""
Recursive MSDA v11 - one-shard worker.

Processes a range of subcluster IDs. Each subcluster is a previously-discovered
genus partition. Runs mini-MSDA on each subcluster's CLS embedding subset to
discover local species count.

Parallelism: joblib n_jobs=32 within a node.
Sharding: SLURM array task picks [shard_start, shard_end).

Input:
  --dataset fish
  --shard-id k   (0-based)
  --n-shards N   (total shards; array job uses %N)
  --partition-npy PATH  (391K int array: image -> genus cluster id)

Output:
  {OUT_DIR}/shard_{shard_id:03d}_of_{n_shards:03d}_v1.json

Author: Ricardo J. M. Veiga
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_msda_core_v1 import run_mini_msda, N_MIN_FOR_MSDA


DATASET_CONFIG = {
    "fish": {
        "cls": ("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
                "00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"),
        "out_dir": ("<CRESCO8_ROOT>/PFS/ltmp/Ensemble_Fishes/"
                    "msda_results_v7_99_10_recursive"),
        "n_images": 391374,
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["fish"], required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--n-shards", type=int, required=True)
    parser.add_argument("--partition-npy", required=True,
                        help="int32 array N images -> genus cluster id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=32)
    args = parser.parse_args()

    cfg = DATASET_CONFIG[args.dataset]
    os.makedirs(cfg["out_dir"], exist_ok=True)
    out_path = os.path.join(cfg["out_dir"],
                            f"shard_{args.shard_id:03d}"
                            f"_of_{args.n_shards:03d}_v1.json")
    if os.path.exists(out_path):
        print(f"Already exists, skipping: {out_path}", flush=True)
        return

    # Load partition
    part = np.load(args.partition_npy)
    assert part.shape[0] == cfg["n_images"], (
        f"partition N={part.shape[0]} != {args.dataset} N={cfg['n_images']}")
    # Unique subcluster IDs (skip -1 if present)
    unique_ids = sorted(int(x) for x in np.unique(part) if x >= 0)
    print(f"Dataset={args.dataset}  N_subclusters={len(unique_ids)}  "
          f"shard={args.shard_id}/{args.n_shards}", flush=True)

    # Partition IDs across shards
    ids_per_shard = int(np.ceil(len(unique_ids) / args.n_shards))
    shard_start = args.shard_id * ids_per_shard
    shard_end = min(shard_start + ids_per_shard, len(unique_ids))
    my_ids = unique_ids[shard_start:shard_end]
    print(f"Shard {args.shard_id}: processing subclusters "
          f"[{shard_start}, {shard_end}) = {len(my_ids)} IDs", flush=True)

    if not my_ids:
        with open(out_path, "w") as f:
            json.dump({"shard_id": args.shard_id,
                       "n_subclusters": 0, "results": []}, f, indent=2)
        return

    # Load CLS embeddings (mmap, then copy to RAM for the shard's subset)
    print(f"Loading CLS ...", flush=True)
    X = np.load(cfg["cls"], mmap_mode="r")
    assert X.shape[0] == cfg["n_images"]

    # Build index lookup per subcluster (only for my_ids)
    id_to_indices = defaultdict(list)
    min_id, max_id = my_ids[0], my_ids[-1]
    my_ids_set = set(my_ids)
    for i, g in enumerate(part):
        g_int = int(g)
        if g_int in my_ids_set:
            id_to_indices[g_int].append(i)

    print(f"Loading CLS into RAM for this shard's indices ...", flush=True)
    t0 = time.time()
    all_my_indices = sorted({i for idxs in id_to_indices.values() for i in idxs})
    X_shard = np.array(X[all_my_indices], dtype=np.float32, order="C")
    idx_to_local = {orig: loc for loc, orig in enumerate(all_my_indices)}
    print(f"  shard N_images={len(all_my_indices)} in {time.time()-t0:.1f}s",
          flush=True)

    # Parallel mini-MSDA
    def _process(sid):
        idxs = id_to_indices[sid]
        local_idxs = [idx_to_local[i] for i in idxs]
        X_sub = X_shard[local_idxs]
        return run_mini_msda(X_sub, subcluster_id=sid, seed=args.seed)

    print(f"Running mini-MSDA (joblib n_jobs={args.n_jobs}) ...", flush=True)
    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=1)(
        delayed(_process)(sid) for sid in my_ids
    )
    print(f"  done in {time.time()-t0:.1f}s", flush=True)

    # Write shard output
    out = {"shard_id": args.shard_id,
           "n_shards": args.n_shards,
           "shard_range": [shard_start, shard_end],
           "n_subclusters": len(my_ids),
           "results": results}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Wrote: {out_path}", flush=True)


if __name__ == "__main__":
    main()
