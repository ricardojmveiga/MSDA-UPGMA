#!/usr/bin/env python3
"""
Build the Genus partition for Recursive MSDA v11.

For FISH: uses the ORACLE genus labels (for sanity validation only - oracle K
is used for sanity only, and this is the validation experiment).

With --source discovered: runs MiniBatchKMeans at K_hat_genus_discovered.

Output: partition npy (N int32 image -> subcluster_id).

Author: Ricardo J. M. Veiga
"""

import argparse
import json
import os
import sys
import time
import numpy as np

DATASET_CONFIG = {
    "fish": {
        "cls": ("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
                "00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"),
        "oracle_genus": ("<CRESCO8_ROOT>/PFS/ltmp/"
                         "C5_EVALUATION/data/ground_truth/"
                         "ground_truth_genus.npy"),
        "K_hat_genus_discovered": 982,   # Placeholder; will be replaced once
                                         # individual_transitions aggregator runs
        "out_dir": ("<CRESCO8_ROOT>/PFS/ltmp/Ensemble_Fishes/"
                    "msda_results_v7_99_10_recursive"),
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["fish"], required=True)
    parser.add_argument("--source", choices=["oracle", "discovered"], required=True,
                        help="oracle = use ground-truth genus labels (Fish sanity); "
                             "discovered = run MBKMeans at K_hat_genus")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = DATASET_CONFIG[args.dataset]
    os.makedirs(cfg["out_dir"], exist_ok=True)

    tag = "oracle" if args.source == "oracle" else "discovered"
    out_path = os.path.join(cfg["out_dir"],
                            f"genus_partition_{tag}_v1.npy")
    meta_path = os.path.join(cfg["out_dir"],
                             f"genus_partition_{tag}_v1.meta.json")
    if os.path.exists(out_path):
        print(f"Partition already exists: {out_path}", flush=True)
        return

    if args.source == "oracle":
        print(f"Loading oracle genus labels: {cfg['oracle_genus']}", flush=True)
        part = np.load(cfg["oracle_genus"]).astype(np.int32)
        meta = {"source": "oracle_genus_labels",
                "n_genera": int((part >= 0).sum() and len(np.unique(part[part >= 0]))),
                "path": cfg["oracle_genus"]}
    else:
        # DISCOVERED: run MBKMeans at K_hat_genus
        from sklearn.cluster import MiniBatchKMeans
        K = cfg["K_hat_genus_discovered"]
        print(f"Running MiniBatchKMeans K={K} on {cfg['cls']} ...", flush=True)
        t0 = time.time()
        X = np.load(cfg["cls"], mmap_mode="r").astype(np.float32)
        X_ram = np.array(X, dtype=np.float32, order="C")
        print(f"  loaded {X_ram.shape} in {time.time()-t0:.1f}s", flush=True)
        t0 = time.time()
        mbk = MiniBatchKMeans(n_clusters=K, n_init=1, batch_size=10000,
                              max_iter=100, random_state=args.seed, verbose=0)
        part = mbk.fit_predict(X_ram).astype(np.int32)
        print(f"  MBKMeans done in {time.time()-t0:.1f}s, "
              f"inertia={mbk.inertia_:.3e}", flush=True)
        meta = {"source": "minibatch_kmeans_discovered",
                "K_hat_genus": K,
                "seed": args.seed,
                "n_iter": mbk.n_iter_,
                "inertia": float(mbk.inertia_),
                "cls_path": cfg["cls"]}

    np.save(out_path, part)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"Wrote: {out_path}", flush=True)
    print(f"Wrote meta: {meta_path}", flush=True)


if __name__ == "__main__":
    main()
