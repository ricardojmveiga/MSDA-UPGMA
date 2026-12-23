#!/usr/bin/env python3
"""
Singleton-genus control - falsification test for Recursive MSDA v11.

Tests: does mini-MSDA correctly return K_hat = 1 on genera that contain
exactly ONE species in the ground-truth taxonomy? If >=90% of singleton
genera return K_hat in {1, 2} (allowing K=2 for within-species morph
variance), the recursive approach is safe. Otherwise, it spuriously
subdivides and the entire Recursive MSDA is falsified.

Dataset: Fish (391K images, 982 genera, 2540 species).
Compute: ~5 min (subset of genera with N>=N_MIN_FOR_MSDA).

Output:
  <CRESCO8_ROOT>/PFS/ltmp/Ensemble_Fishes/msda_results_v7_99_10_recursive/singleton_genus_control_v1.json

Author: Ricardo J. M. Veiga
"""

import json
import os
import sys
import time
from collections import Counter, defaultdict
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_msda_core_v1 import run_mini_msda, N_MIN_FOR_MSDA

CLS_PATH = ("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
            "00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy")
GENUS_LABELS = ("<CRESCO8_ROOT>/PFS/ltmp/"
                "C5_EVALUATION/data/ground_truth/ground_truth_genus.npy")
SPECIES_LABELS = ("<CRESCO8_ROOT>/PFS/ltmp/"
                  "C5_EVALUATION/data/ground_truth/ground_truth_species.npy")
OUTPUT = ("<CRESCO8_ROOT>/PFS/ltmp/Ensemble_Fishes/"
          "msda_results_v7_99_10_recursive/singleton_genus_control_v1.json")

PASS_RATE_GATE = 0.90   # >=90% of singleton genera must return K_hat in {1,2}


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    print("=" * 78, flush=True)
    print("Singleton-genus control — Recursive MSDA falsification test", flush=True)
    print("=" * 78, flush=True)

    # Load data
    print("Loading CLS embeddings ...", flush=True)
    t0 = time.time()
    X = np.load(CLS_PATH, mmap_mode="r")
    print(f"  shape={X.shape} dtype={X.dtype} in {time.time()-t0:.1f}s", flush=True)

    print("Loading genus + species labels ...", flush=True)
    gt_genus = np.load(GENUS_LABELS)
    gt_species = np.load(SPECIES_LABELS)
    assert gt_genus.shape[0] == X.shape[0], "Genus labels N != CLS N"
    assert gt_species.shape[0] == X.shape[0], "Species labels N != CLS N"

    # Identify singleton genera (genus with exactly 1 species in GT)
    genus_to_species = defaultdict(set)
    for g, s in zip(gt_genus, gt_species):
        if g >= 0 and s >= 0:
            genus_to_species[int(g)].add(int(s))
    singleton_genera = [g for g, sp in genus_to_species.items() if len(sp) == 1]
    print(f"Singleton genera (1 species): {len(singleton_genera)} of "
          f"{len(genus_to_species)} total", flush=True)

    # Filter singletons by N>=N_MIN_FOR_MSDA (otherwise SKIP is trivially K=1)
    testable_singletons = []
    for g in singleton_genera:
        idx = np.where(gt_genus == g)[0]
        if len(idx) >= N_MIN_FOR_MSDA:
            testable_singletons.append((g, idx))
    print(f"Testable (N >= {N_MIN_FOR_MSDA}): {len(testable_singletons)}",
          flush=True)

    if not testable_singletons:
        print("No testable singletons — gate INCONCLUSIVE", flush=True)
        with open(OUTPUT, "w") as f:
            json.dump({"verdict": "INCONCLUSIVE",
                       "n_testable": 0}, f, indent=2)
        return

    # Stage CLS into RAM for speed
    print("Loading CLS into RAM ...", flush=True)
    t0 = time.time()
    X_ram = np.array(X, dtype=np.float32, order="C")
    print(f"  done in {time.time()-t0:.1f}s", flush=True)

    # Parallel mini-MSDA on singletons
    def _process(g_idx):
        g, idx = g_idx
        X_subset = X_ram[idx]
        r = run_mini_msda(X_subset, subcluster_id=g, seed=42)
        return r

    print(f"Running mini-MSDA on {len(testable_singletons)} singleton genera "
          f"(joblib n_jobs=32) ...", flush=True)
    t0 = time.time()
    results = Parallel(n_jobs=32, backend="loky", verbose=5)(
        delayed(_process)(x) for x in testable_singletons
    )
    print(f"  done in {time.time()-t0:.1f}s", flush=True)

    # Analyze
    K_hat_counter = Counter(r["local_K_hat"] for r in results)
    n_Khat_1 = sum(1 for r in results if r["local_K_hat"] == 1)
    n_Khat_2 = sum(1 for r in results if r["local_K_hat"] == 2)
    n_pass = n_Khat_1 + n_Khat_2
    pass_rate = n_pass / len(results)
    over_count = sum(1 for r in results if r["flag"] == "OVER")
    under_count = sum(1 for r in results if r["flag"] == "UNDER")

    verdict = "PASS" if pass_rate >= PASS_RATE_GATE else "FAIL"
    print("-" * 78, flush=True)
    print(f"K_hat distribution: {dict(K_hat_counter.most_common())}", flush=True)
    print(f"K_hat in {{1,2}}: {n_pass}/{len(results)} = {pass_rate:.1%}",
          flush=True)
    print(f"OVER-flagged:  {over_count}", flush=True)
    print(f"UNDER-flagged: {under_count}", flush=True)
    print(f"Gate threshold: {PASS_RATE_GATE:.0%}", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    if verdict == "FAIL":
        print("FALSIFIED: mini-MSDA over-subdivides singleton genera. "
              "Abort recursive pipeline.", flush=True)

    # Write output
    out = {"verdict": verdict,
           "pass_rate": pass_rate,
           "pass_rate_gate": PASS_RATE_GATE,
           "n_testable": len(results),
           "n_Khat_1": n_Khat_1,
           "n_Khat_2": n_Khat_2,
           "n_pass_Khat_le_2": n_pass,
           "n_over": over_count,
           "n_under": under_count,
           "K_hat_distribution": dict(K_hat_counter),
           "per_genus": results}
    with open(OUTPUT, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nWrote: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
