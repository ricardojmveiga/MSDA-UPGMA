#!/usr/bin/env python3
"""
Within-genus species-resolution probe (Fish oracle).

Question: does DINOv3-7B CLS encode species-level info WITHIN a genus?
If yes, constrained recursive MSDA has real information to work with.
If no, no method will recover species from this embedding - ceiling is fundamental.

Protocol:
  For each multi-species Fish genus (K_species_in_genus > 1):
    - extract Z_local (embeddings of images in that genus)
    - cluster Z_local at K = K_species_in_genus (oracle K, not discovered)
    - measure NMI(kmeans_labels, oracle_species_labels)
  Report: mean/median NMI, distribution, breakdown by genus size

Runtime: ~2-3 min on 16 CPU cores.
"""

import os
import time
import json
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (normalized_mutual_info_score,
                             adjusted_rand_score)

CLS_PATH = ("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
            "00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy")
GENUS_GT = ("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
            "data/ground_truth/ground_truth_genus.npy")
SPECIES_GT = ("<CRESCO8_ROOT>/PFS/ltmp/"
              "C5_EVALUATION/data/ground_truth/ground_truth_species.npy")
OUT = ("<CRESCO8_ROOT>/PFS/ltmp/Ensemble_Fishes/"
       "msda_results_v7_99_10_recursive/within_genus_species_probe_v1.json")

MIN_N_PER_GENUS = 10    # need at least 10 images to cluster meaningfully
SEED = 42


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    print("=" * 78, flush=True)
    print("Within-Genus Species-Resolution Probe (Fish oracle)", flush=True)
    print("=" * 78, flush=True)

    print("Loading data ...", flush=True)
    t0 = time.time()
    Z = np.load(CLS_PATH, mmap_mode="r").astype(np.float32)
    gt_genus = np.load(GENUS_GT)
    gt_species = np.load(SPECIES_GT)
    print(f"  Z shape={Z.shape}, gt_genus shape={gt_genus.shape}, "
          f"loaded in {time.time()-t0:.1f}s", flush=True)

    # Enumerate genera and their species
    genus_to_idx = defaultdict(list)
    for i, g in enumerate(gt_genus):
        if g >= 0:
            genus_to_idx[int(g)].append(i)

    # Classify genera by how many unique species they contain
    multi_species_genera = []
    singleton_genera = 0
    for g, idxs in genus_to_idx.items():
        species_in_genus = np.unique(gt_species[idxs])
        species_in_genus = species_in_genus[species_in_genus >= 0]
        n_species = len(species_in_genus)
        if n_species < 2:
            singleton_genera += 1
        elif len(idxs) < MIN_N_PER_GENUS:
            pass  # too few images, skip
        else:
            multi_species_genera.append({"genus_id": g, "n_images": len(idxs),
                                         "n_species": n_species,
                                         "indices": idxs})

    print(f"\nGenera: {len(genus_to_idx)} total", flush=True)
    print(f"  singleton (1 species): {singleton_genera}", flush=True)
    print(f"  multi-species testable (>=2 species, >=10 imgs): "
          f"{len(multi_species_genera)}", flush=True)

    # For each multi-species genus, cluster at oracle K and measure NMI
    print(f"\nClustering within {len(multi_species_genera)} multi-species genera...",
          flush=True)
    results = []
    t0 = time.time()
    for k, rec in enumerate(multi_species_genera):
        idx = rec["indices"]
        X_local = Z[idx]
        true_species = gt_species[idx]

        K_true = rec["n_species"]
        km = KMeans(n_clusters=K_true, n_init=3, max_iter=100,
                    random_state=SEED, tol=1e-3).fit(X_local)
        pred = km.labels_

        nmi = normalized_mutual_info_score(true_species, pred)
        ari = adjusted_rand_score(true_species, pred)

        results.append({
            "genus_id": rec["genus_id"], "n_images": rec["n_images"],
            "n_species": K_true, "nmi": float(nmi), "ari": float(ari),
        })
        if (k + 1) % 100 == 0:
            print(f"  {k+1}/{len(multi_species_genera)}  "
                  f"median NMI so far: "
                  f"{np.median([r['nmi'] for r in results]):.3f}", flush=True)

    elapsed = time.time() - t0
    print(f"\n  Done in {elapsed:.1f}s ({elapsed/len(multi_species_genera)*1000:.1f}ms/genus)",
          flush=True)

    # Aggregate
    nmis = np.array([r["nmi"] for r in results])
    aris = np.array([r["ari"] for r in results])
    ns = np.array([r["n_images"] for r in results])
    ks = np.array([r["n_species"] for r in results])

    print("\n" + "=" * 78, flush=True)
    print("RESULTS", flush=True)
    print("=" * 78, flush=True)
    print(f"N multi-species genera tested: {len(nmis)}", flush=True)
    print(f"\nNMI within-genus species recovery:", flush=True)
    print(f"  mean={nmis.mean():.3f}  median={np.median(nmis):.3f}  "
          f"std={nmis.std():.3f}", flush=True)
    print(f"  quantiles 10/25/50/75/90%: "
          f"{np.percentile(nmis,[10,25,50,75,90])}", flush=True)
    print(f"\nARI within-genus species recovery:", flush=True)
    print(f"  mean={aris.mean():.3f}  median={np.median(aris):.3f}", flush=True)

    # Breakdown by genus size (n_species per genus)
    print(f"\nNMI by n_species_per_genus:", flush=True)
    for lo, hi in [(2, 2), (3, 3), (4, 5), (6, 10), (11, 100)]:
        mask = (ks >= lo) & (ks <= hi)
        if mask.sum() > 0:
            print(f"  K_species in [{lo},{hi}]: n_genera={mask.sum():4d}  "
                  f"mean_NMI={nmis[mask].mean():.3f}  "
                  f"median_NMI={np.median(nmis[mask]):.3f}", flush=True)

    # VERDICT
    print("\n" + "=" * 78, flush=True)
    median_nmi = float(np.median(nmis))
    if median_nmi >= 0.60:
        verdict = "STRONG_WITHIN_GENUS_SIGNAL"
        note = (f"median within-genus NMI = {median_nmi:.3f} >= 0.60. "
                "DINOv3-7B DOES encode species info within genus. "
                "Constrained recursive MSDA (BIC/dip-test) CAN work.")
    elif median_nmi >= 0.30:
        verdict = "PARTIAL_WITHIN_GENUS_SIGNAL"
        note = (f"median within-genus NMI = {median_nmi:.3f} in [0.30, 0.60). "
                "Partial signal. Constrained recursive MSDA might give "
                "~1.5-2x species count, noisy per-genus.")
    else:
        verdict = "INFORMATION_CEILING_CONFIRMED"
        note = (f"median within-genus NMI = {median_nmi:.3f} < 0.30. "
                "DINOv3-7B does NOT resolve species within genus. "
                "Information ceiling is at genus resolution. "
                "No method (including constrained recursion) will recover "
                "species from this embedding. Skip recursion.")
    print(f"VERDICT: {verdict}", flush=True)
    print(f"  {note}", flush=True)
    print("=" * 78, flush=True)

    out = {
        "dataset": "Fish Ensemble",
        "backbone": "DINOv3-7B CLS 512px",
        "n_multi_species_genera": len(nmis),
        "nmi_mean": float(nmis.mean()),
        "nmi_median": median_nmi,
        "nmi_std": float(nmis.std()),
        "nmi_quantiles": [float(x) for x in np.percentile(nmis, [10,25,50,75,90])],
        "ari_mean": float(aris.mean()),
        "ari_median": float(np.median(aris)),
        "per_genus_size_breakdown": {
            "2": {"n": int((ks==2).sum()), "nmi_mean": float(nmis[ks==2].mean()) if (ks==2).any() else None},
            "3": {"n": int((ks==3).sum()), "nmi_mean": float(nmis[ks==3].mean()) if (ks==3).any() else None},
            "4-5": {"n": int(((ks>=4)&(ks<=5)).sum()),
                    "nmi_mean": float(nmis[(ks>=4)&(ks<=5)].mean()) if ((ks>=4)&(ks<=5)).any() else None},
            "6-10": {"n": int(((ks>=6)&(ks<=10)).sum()),
                     "nmi_mean": float(nmis[(ks>=6)&(ks<=10)].mean()) if ((ks>=6)&(ks<=10)).any() else None},
            "11+": {"n": int((ks>=11).sum()),
                    "nmi_mean": float(nmis[ks>=11].mean()) if (ks>=11).any() else None},
        },
        "verdict": verdict,
        "note": note,
        "seed": SEED,
        "per_genus_results": results[:20],  # only save first 20 for space
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nWrote: {OUT}", flush=True)


if __name__ == "__main__":
    main()
