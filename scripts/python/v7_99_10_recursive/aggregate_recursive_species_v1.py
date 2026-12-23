#!/usr/bin/env python3
"""
Aggregate Recursive MSDA v11 shards into final species partition + validate.

Steps:
1. Read all shard_*_v1.json files for the dataset.
2. Combine per-subcluster K_hat_local into global species partition:
   each image i gets species_label = (genus_id, local_species_id_within_genus).
3. Compute NMI, AMI, ARI vs oracle species labels.
4. Apply PRE-REGISTERED gate:
   Fish: NMI >= 0.70 AND K_hat_total in [1778, 3810]
5. Report flag distribution (SKIP/UNDER/OVER/OK) + global failure thresholds.

Author: Ricardo J. M. Veiga
"""

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict
import numpy as np


DATASET_CONFIG = {
    "fish": {
        "cls": ("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
                "00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"),
        "oracle_species": ("<CRESCO8_ROOT>/PFS/ltmp/"
                           "C5_EVALUATION/data/ground_truth/"
                           "ground_truth_species.npy"),
        "results_dir": ("<CRESCO8_ROOT>/PFS/ltmp/Ensemble_Fishes/"
                        "msda_results_v7_99_10_recursive"),
        "n_images": 391374,
        "oracle_K_species": 2540,
        "gate_NMI": 0.70,
        "gate_K_low": 1778,
        "gate_K_high": 3810,
        "gate_ARI": None,
    },
}

GLOBAL_FLAG_OVER_MAX = 0.20    # >20% OVER flagged subclusters = structural failure
GLOBAL_FLAG_UNDER_MAX = 0.30   # >30% UNDER flagged = under-subdivision failure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["fish"], required=True)
    parser.add_argument("--partition-npy", required=True)
    parser.add_argument("--source-tag", default="oracle",
                        help="oracle|discovered — for output filename")
    args = parser.parse_args()

    cfg = DATASET_CONFIG[args.dataset]

    # Read shards
    shard_glob = os.path.join(cfg["results_dir"], "shard_*_v1.json")
    shard_files = sorted(glob.glob(shard_glob))
    if not shard_files:
        print(f"ERROR: no shards found at {shard_glob}", file=sys.stderr)
        sys.exit(1)
    print(f"Reading {len(shard_files)} shards ...", flush=True)
    all_results = []
    for sf in shard_files:
        with open(sf) as f:
            d = json.load(f)
        all_results.extend(d.get("results", []))
    print(f"Total subclusters scored: {len(all_results)}", flush=True)

    # Load partition + oracle species labels
    part = np.load(args.partition_npy)
    gt_sp = np.load(cfg["oracle_species"])
    assert part.shape[0] == cfg["n_images"] == gt_sp.shape[0], "alignment error"

    # Index per subcluster
    id_to_indices = defaultdict(list)
    for i, g in enumerate(part):
        if int(g) >= 0:
            id_to_indices[int(g)].append(i)

    # Build recursive species partition
    # Each image gets a unique species_id = subcluster_offset + local_species_id
    print("Building recursive species partition ...", flush=True)
    species_labels = np.full(cfg["n_images"], -1, dtype=np.int64)
    global_species_offset = 0
    flag_counter = Counter()
    K_hat_total = 0

    # Load CLS ONCE for the local K-Means (to assign local_species_id per image)
    print("Loading CLS (mmap) ...", flush=True)
    X = np.load(cfg["cls"], mmap_mode="r")

    t0 = time.time()
    from sklearn.cluster import KMeans
    for r in all_results:
        sid = r["subcluster_id"]
        K_local = r["local_K_hat"]
        flag_counter[r["flag"]] += 1
        idxs = id_to_indices.get(sid, [])
        if not idxs:
            continue
        if K_local <= 1:
            # Assign all images in this subcluster to one species
            species_labels[idxs] = global_species_offset
            global_species_offset += 1
        else:
            # Run deterministic K-Means at K_local to get local species assignment
            X_sub = np.array(X[idxs], dtype=np.float32)
            K_fit = min(K_local, len(idxs))
            km = KMeans(n_clusters=int(K_fit), n_init=1, max_iter=50,
                        random_state=42, tol=1e-3)
            local_labels = km.fit_predict(X_sub)
            species_labels[idxs] = global_species_offset + local_labels
            global_species_offset += int(K_fit)
        K_hat_total += max(1, K_local)
    print(f"Partition built in {time.time()-t0:.1f}s; "
          f"K_hat_total={K_hat_total}, unique species labels="
          f"{len(np.unique(species_labels[species_labels >= 0]))}",
          flush=True)

    # Compute metrics against oracle species
    print("Computing NMI/AMI/ARI ...", flush=True)
    t0 = time.time()
    valid = (species_labels >= 0) & (gt_sp >= 0)
    from sklearn.metrics import (normalized_mutual_info_score,
                                 adjusted_mutual_info_score,
                                 adjusted_rand_score)
    nmi = float(normalized_mutual_info_score(gt_sp[valid], species_labels[valid]))
    ami = float(adjusted_mutual_info_score(gt_sp[valid], species_labels[valid]))
    ari = float(adjusted_rand_score(gt_sp[valid], species_labels[valid]))
    print(f"  NMI={nmi:.4f}  AMI={ami:.4f}  ARI={ari:.4f}  "
          f"(in {time.time()-t0:.1f}s, N_valid={valid.sum():,})", flush=True)

    # Pre-registered gate
    n_total = len(all_results)
    frac_over = flag_counter.get("OVER", 0) / n_total if n_total else 0
    frac_under = flag_counter.get("UNDER", 0) / n_total if n_total else 0
    frac_skip = flag_counter.get("SKIP", 0) / n_total if n_total else 0

    gate_fail_reasons = []
    if nmi < cfg["gate_NMI"]:
        gate_fail_reasons.append(f"NMI {nmi:.3f} < {cfg['gate_NMI']}")
    if cfg["gate_ARI"] is not None and ari < cfg["gate_ARI"]:
        gate_fail_reasons.append(f"ARI {ari:.3f} < {cfg['gate_ARI']}")
    if not (cfg["gate_K_low"] <= K_hat_total <= cfg["gate_K_high"]):
        gate_fail_reasons.append(
            f"K_hat_total {K_hat_total} outside [{cfg['gate_K_low']}, "
            f"{cfg['gate_K_high']}]")
    if frac_over > GLOBAL_FLAG_OVER_MAX:
        gate_fail_reasons.append(
            f"fraction_OVER {frac_over:.1%} > {GLOBAL_FLAG_OVER_MAX:.0%}")
    if frac_under > GLOBAL_FLAG_UNDER_MAX:
        gate_fail_reasons.append(
            f"fraction_UNDER {frac_under:.1%} > {GLOBAL_FLAG_UNDER_MAX:.0%}")

    verdict = "PASS" if not gate_fail_reasons else "FAIL"

    print("\n" + "=" * 78, flush=True)
    print(f"RECURSIVE MSDA v11 — {args.dataset.upper()} VERDICT: {verdict}",
          flush=True)
    print("=" * 78, flush=True)
    print(f"  NMI = {nmi:.4f}   gate >= {cfg['gate_NMI']}",
          flush=True)
    if cfg["gate_ARI"] is not None:
        print(f"  ARI = {ari:.4f}   gate >= {cfg['gate_ARI']}",
              flush=True)
    print(f"  AMI = {ami:.4f}", flush=True)
    print(f"  K_hat_total = {K_hat_total}   gate in "
          f"[{cfg['gate_K_low']}, {cfg['gate_K_high']}]   "
          f"(oracle = {cfg['oracle_K_species']})", flush=True)
    print(f"  Flag distribution: {dict(flag_counter)}", flush=True)
    print(f"  frac_OVER = {frac_over:.1%}  (max {GLOBAL_FLAG_OVER_MAX:.0%})",
          flush=True)
    print(f"  frac_UNDER = {frac_under:.1%}  (max {GLOBAL_FLAG_UNDER_MAX:.0%})",
          flush=True)
    if gate_fail_reasons:
        print(f"\n  GATE FAIL REASONS:", flush=True)
        for rr in gate_fail_reasons:
            print(f"    - {rr}", flush=True)

    # Save output
    out_path = os.path.join(
        cfg["results_dir"],
        f"recursive_msda_{args.dataset}_{args.source_tag}_aggregate_v1.json")
    out = {
        "dataset": args.dataset,
        "source_tag": args.source_tag,
        "n_subclusters": n_total,
        "n_images": int(cfg["n_images"]),
        "oracle_K_species": int(cfg["oracle_K_species"]),
        "K_hat_total": int(K_hat_total),
        "metrics": {"NMI": nmi, "AMI": ami, "ARI": ari,
                    "N_valid": int(valid.sum())},
        "flags": dict(flag_counter),
        "frac_over": float(frac_over),
        "frac_under": float(frac_under),
        "frac_skip": float(frac_skip),
        "gate": {
            "NMI_min": cfg["gate_NMI"],
            "ARI_min": cfg["gate_ARI"],
            "K_hat_range": [cfg["gate_K_low"], cfg["gate_K_high"]],
            "frac_over_max": GLOBAL_FLAG_OVER_MAX,
            "frac_under_max": GLOBAL_FLAG_UNDER_MAX,
        },
        "verdict": verdict,
        "gate_fail_reasons": gate_fail_reasons,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)

    # Also save the species partition for downstream use
    part_out = os.path.join(
        cfg["results_dir"],
        f"recursive_species_partition_{args.dataset}_{args.source_tag}_v1.npy")
    np.save(part_out, species_labels)
    print(f"\nAggregate JSON: {out_path}", flush=True)
    print(f"Species partition: {part_out}", flush=True)


if __name__ == "__main__":
    main()
