#!/usr/bin/env python3
"""
Hierarchy battery at MSDA-discovered K (the FULL OC-UPGMA + MSDA pipeline).

Identical pipeline to ``hierarchy_battery_v1.py`` except that the fcluster cut
uses MSDA-discovered K values instead of oracle K. The MSDA-discovered K values
used for the cut are:

    Order   K_disc = 71    (oracle 68,  +4.4%)
    Family  K_disc = 263   (oracle 252, +4.0%)
    Genus   K_disc = 1034  (oracle 982, +5.3%)
    Species K_disc = 2646  (oracle 2540, +4.2%, deterministic via erank)

For each seed, the same GPU Lloyd's K-means produces micro-cluster centroids,
the same cosine UPGMA produces the dendrogram, and the only change is the
cluster-count argument passed to scipy.cluster.hierarchy.fcluster.

Outputs:
    hierarchy_battery_msda_k_v1_results.json

Wall-clock target on RTX 3090: ~35 min for 5 seeds.
"""
from __future__ import annotations
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hierarchy_battery_v1 import (
    gpu_kmeans, encode_labels, evaluate_partition_battery,
    t, LEVELS, SEEDS, K_MICRO,
    EMB_PATH, PATHS_JSON, TAXONOMY_CSV, COLUMN_MAP,
)

OUTPUT_JSON = Path(__file__).resolve().parent / "hierarchy_battery_msda_k_v1_results.json"

# MSDA-discovered K per level used for the cut
MSDA_K = {"Order": 71, "Family": 263, "Genus": 1034, "Species": 2646}


def main() -> None:
    t0 = time.time()
    warnings.filterwarnings("ignore", category=UserWarning)
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    t(f"GPU: {torch.cuda.get_device_name(0)}", t0)

    t("Loading paths.json", t0)
    with open(PATHS_JSON) as f:
        paths = json.load(f)
    species_per_image = np.array(
        [Path(p).parent.name for p in paths], dtype=object)
    N = len(species_per_image)
    t(f"  {N:,} images", t0)

    t("Loading dual-taxonomy CSV", t0)
    tax = pd.read_csv(TAXONOMY_CSV).set_index("Species")
    labels_per_level = {}
    for level in LEVELS:
        if level == "Species":
            y = species_per_image
        else:
            col = COLUMN_MAP[level]
            mapper = tax[col].to_dict()
            y = np.array([mapper.get(s, "UNKNOWN")
                          for s in species_per_image], dtype=object)
        labels_per_level[level] = encode_labels(y)
        t(f"  {level}: {len(np.unique(labels_per_level[level])):,} classes "
          f"(true)  -- MSDA-K = {MSDA_K[level]}", t0)
    species_int = labels_per_level["Species"]

    t("Loading embeddings (6.4 GB)", t0)
    Z = np.load(EMB_PATH).astype(np.float32, copy=False)
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    np.divide(Z, norms, out=Z)
    del norms
    Z_gpu = torch.from_numpy(Z).to(device, non_blocking=True)
    torch.cuda.synchronize()
    t(f"VRAM free: {torch.cuda.mem_get_info()[0]/1e9:.1f} GB", t0)

    all_results = {"seeds": SEEDS, "MSDA_K": MSDA_K, "K_micro": K_MICRO,
                   "note": "Re-cut OC-UPGMA dendrogram at MSDA-discovered K "
                           "instead of oracle K.",
                   "per_seed": {}}

    for seed in SEEDS:
        t(f"================ SEED {seed} ================", t0)
        # GPU K-means at K_micro = 5000 (identical to hierarchy_battery_v1)
        centroids, micro_assign = gpu_kmeans(Z_gpu, K_MICRO, seed, t0,
                                              label_prefix=f"  seed={seed} ")
        micro_np = micro_assign.cpu().numpy()
        centroids_np = centroids.cpu().numpy().astype(np.float32, copy=False)

        # Pdist + cosine similarity matrix (for Dasgupta)
        d_cond = pdist(centroids_np, metric="cosine")
        S_sq = 1.0 - squareform(d_cond)
        np.fill_diagonal(S_sq, 1.0)

        # OC-UPGMA at MSDA-K
        t("  Linkage=average (OC-UPGMA at MSDA-K)", t0)
        Z_link = linkage(d_cond, method="average")
        preds_per_level = {}
        for level in LEVELS:
            K_msda = MSDA_K[level]
            macro = fcluster(Z_link, t=K_msda, criterion="maxclust")
            preds_per_level[level] = macro[micro_np]
            t(f"    {level}: cut at K={K_msda} -> "
              f"{len(np.unique(preds_per_level[level]))} clusters", t0)
        seed_results = {"OC-UPGMA at MSDA-K": evaluate_partition_battery(
            preds_per_level, labels_per_level, "OC-UPGMA (MSDA-K)", t0,
            with_tree=(Z_link, S_sq, micro_np, species_int))}

        all_results["per_seed"][str(seed)] = seed_results
        all_results["wall_clock_seconds"] = time.time() - t0
        with open(OUTPUT_JSON, "w") as f:
            json.dump(all_results, f, indent=2)
        t(f"  Intermediate save complete", t0)
        torch.cuda.empty_cache()

    # Aggregate summary
    M = "OC-UPGMA at MSDA-K"
    summary = {M: {"per_level": {}}}
    for level in LEVELS:
        vals = {k: [] for k in ["NMI", "ARI", "AMI", "BCubed_P_mean"]}
        for s in SEEDS:
            pl = all_results["per_seed"][str(s)][M]["per_level"][level]
            for k in vals:
                vals[k].append(pl[k])
        for k, arr in vals.items():
            a = np.array(arr)
            summary[M]["per_level"].setdefault(level, {})
            summary[M]["per_level"][level][f"{k}_mean"] = float(a.mean())
            summary[M]["per_level"][level][f"{k}_std"] = float(a.std(ddof=1))
    for k in ["path_purity_arith", "path_purity_geom", "hP_hR_hF1", "FPA",
              "Dasgupta_norm", "DP_pair_weighted", "DP_uniform"]:
        vs = [all_results["per_seed"][str(s)][M].get(k) for s in SEEDS
              if isinstance(all_results["per_seed"][str(s)][M].get(k),
                            (int, float))]
        if vs:
            arr = np.array(vs)
            summary[M][f"{k}_mean"] = float(arr.mean())
            summary[M][f"{k}_std"] = float(arr.std(ddof=1))
            summary[M][f"{k}_per_seed"] = vs
    all_results["summary"] = summary
    all_results["wall_clock_seconds"] = time.time() - t0
    with open(OUTPUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    t(f"Saved final to {OUTPUT_JSON}", t0)
    t(f"Total wall-clock: {(time.time()-t0)/60:.1f} min", t0)

    print("\n=== OC-UPGMA at MSDA-K summary ===")
    a = summary[M]
    for level in LEVELS:
        pl = a["per_level"][level]
        print(f"  {level:<8} NMI {pl['NMI_mean']:.4f}+-{pl['NMI_std']:.4f}  "
              f"AMI {pl['AMI_mean']:.4f}+-{pl['AMI_std']:.4f}  "
              f"BCubed-P {pl['BCubed_P_mean_mean']:.4f}+-{pl['BCubed_P_mean_std']:.4f}")
    print(f"  hF1={a.get('hP_hR_hF1_mean', float('nan')):.4f}+-{a.get('hP_hR_hF1_std',0):.4f}  "
          f"FPA={a.get('FPA_mean', float('nan')):.4f}  "
          f"PP-arith={a.get('path_purity_arith_mean', float('nan')):.4f}  "
          f"Dasgupta={a.get('Dasgupta_norm_mean', float('nan')):.4f}  "
          f"DP-pw={a.get('DP_pair_weighted_mean', float('nan')):.4f}")


if __name__ == "__main__":
    main()
