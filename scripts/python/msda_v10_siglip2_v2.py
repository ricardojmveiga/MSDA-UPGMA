#!/usr/bin/env python3
"""
MSDA v10 on SigLIP-2 So400m staircase (v2)
=============================================
Reuses the cross-backbone pipeline exactly.
"""

import numpy as np
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from msda_v10_data_driven import (
    extract_all_signals,
    discover_L_elbow,
    refine_with_windows,
    N_SIGMA,
)
from msda_v10_cross_backbone import run_msda_v10_for_backbone, ORACLE

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
STAIRCASE_DIR = f"{BASE}/siglip2_staircase"
SEEDS = [42, 123, 456, 789, 2024]
OUTPUT = f"{BASE}/msda_results/msda_v10_siglip2_v1.json"


def main():
    print("=" * 60)
    print("MSDA v10 on SigLIP-2 So400m Staircases")
    print(f"Date: {datetime.now().isoformat()}")
    print("=" * 60)

    results = []
    go_count = 0

    for seed in SEEDS:
        path = os.path.join(STAIRCASE_DIR, f"staircase_seed{seed}.npz")
        meta_path = os.path.join(STAIRCASE_DIR, f"staircase_seed{seed}_meta.json")

        if not os.path.exists(path):
            print(f"\nSeed {seed}: NOT FOUND")
            continue

        data = np.load(path)
        K = data["K"]
        nmi = data["nmi"]
        inp = data["inp"]

        with open(meta_path) as f:
            meta = json.load(f)
        K_species = meta.get("K_species", meta.get("rankme", 504))

        print(f"\n--- Seed {seed} (K_species={K_species}, {len(K)} points) ---")

        result = run_msda_v10_for_backbone(K, nmi, inp, seed, K_species)
        results.append(result)

        if result.get("go") == "GO":
            go_count += 1

        print(f"  L*={result.get('L_star')}  h_ISJ={result.get('h_ISJ')}")
        print(f"  Discovered: {result.get('discovered')}")
        print(f"  Errors: {result.get('errors')}")
        print(f"  => {result.get('go')}")

    output = {
        "method": "MSDA_v10_SigLIP2",
        "date": datetime.now().isoformat(),
        "backbone": "SigLIP-2 So400m (google/siglip2-so400m-patch14-384)",
        "dim": 1152,
        "description": "Contrastive vision-language, 400M params, 384px",
        "oracle_K": ORACLE,
        "go_rate": f"{go_count}/{len(results)}",
        "results": results,
    }

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"GO rate: {go_count}/{len(results)}")
    print(f"Saved: {OUTPUT}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
