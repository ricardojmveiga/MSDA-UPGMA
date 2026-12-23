#!/usr/bin/env python3
"""
MSDA v10 Cross-Backbone Analysis
==================================

Runs MSDA v10 (data-driven) on staircases from different backbone models:
- DINOv3-7B (4096-dim) - reference
- BioCLIP-2 (768-dim)  - supervised baseline
- DINOv2-g/14 (1536-dim) - previous-generation SSL

Purpose: Test whether MSDA's level-discovery capability is backbone-agnostic.
This is a key experiment for the paper - demonstrates that MSDA
discovers the same taxonomic levels regardless of the backbone used, or reveals
backbone-specific limitations.

Usage:
    python3 scripts/msda_v10_cross_backbone.py

Output:
    msda_results/msda_v10_cross_backbone.json

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import numpy as np
import json
import os
import sys
from datetime import datetime
from collections import Counter
from pathlib import Path

# Import MSDA v10 core functions
sys.path.insert(0, str(Path(__file__).parent))
from msda_v10_data_driven import (
    extract_all_signals,
    discover_L_elbow,
    compute_m_isj,
    refine_with_windows,
    bootstrap_ci,
    SIGMAS,
    N_SIGMA,
)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
ORACLE = {"order": 68, "family": 252, "genus": 982, "species": 2540}
SEEDS = [42, 123, 456, 789, 2024]

BACKBONES = {
    "DINOv3-7B": {
        "staircase_dir": f"{BASE}/hadak_v10_0_1_results",
        "staircase_template": "hadak_v10_0_1_staircase_seed{seed}.npz",
        "dim": 4096,
        "description": "Self-supervised, 6.7B params, 512px",
    },
    "BioCLIP-2": {
        "staircase_dir": f"{BASE}/bioclip2_staircase",
        "staircase_template": "staircase_seed{seed}.npz",
        "dim": 768,
        "description": "Supervised (taxonomic text), 304M params, 224px",
    },
    "DINOv2-g/14": {
        "staircase_dir": f"{BASE}/dinov2g_staircase",
        "staircase_template": "staircase_seed{seed}.npz",
        "dim": 1536,
        "description": "Self-supervised, 1.1B params, 518px",
    },
}

OUTPUT_DIR = f"{BASE}/msda_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# MSDA v10 PIPELINE (adapted from msda_v10_data_driven.py)
# ============================================================================

def run_msda_v10_for_backbone(K, nmi, inp, seed_label, K_species):
    """
    Run MSDA v10 pipeline on a single staircase.

    K_species is passed in (from the staircase's RankMe), not hardcoded.
    """
    K = K.astype(float)
    nmi = nmi.astype(float)
    inp = inp.astype(float)

    # Filter to K < K_species * 0.9 (same as original)
    mask = K < K_species * 0.9
    K_filtered = K[mask]
    nmi_filtered = nmi[mask]
    inp_filtered = inp[mask]

    # Stage 0: Signal extraction (using K_species for upper bound)
    # We need to temporarily set the module-level RANKME_SPECIES
    import msda_v10_data_driven as msda_mod
    old_rankme = msda_mod.RANKME_SPECIES
    msda_mod.RANKME_SPECIES = K_species

    try:
        nmi_infl, nmi_d2, inp_d1 = extract_all_signals(K, nmi, inp)
        all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

        if len(nmi_infl) < 9:
            return {
                "seed": seed_label, "version": "v10", "K_species": K_species,
                "error": "too_few_signals", "n_signals": len(nmi_infl), "go": "NO-GO",
            }

        positions = np.array([np.log(x[0]) for x in nmi_infl])

        # P1: Elbow L-discovery
        L_star, L_diag = discover_L_elbow(positions)

        # P3: ISJ bandwidth
        from KDEpy import FFTKDE
        h_ISJ = float(FFTKDE(bw='ISJ').fit(positions).bw)
        m_v10 = float(np.exp(N_SIGMA * h_ISJ))

        # K-means centers for window construction
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=L_star, random_state=42, n_init=10)
        km.fit(positions.reshape(-1, 1))
        centers = sorted(km.cluster_centers_.ravel())
        centers_K = [int(round(np.exp(c))) for c in centers]

        # Stages 4+5: Cascaded windows
        result, refinement_diag = refine_with_windows(all_signals, centers_K, m_v10, k_species=K_species)

        # Evaluate against oracle
        errors = {}
        go = True
        failed_levels = []
        for level in ["order", "family", "genus"]:
            if result.get(level) is not None:
                err = abs(result[level] - ORACLE[level]) / ORACLE[level] * 100
                errors[level] = round(err, 2)
                if err > 20:
                    go = False
                    failed_levels.append(level)
            else:
                errors[level] = None
                go = False
                failed_levels.append(level)

        # Species error (vs oracle, not vs RankMe)
        errors["species"] = round(abs(K_species - ORACLE["species"]) / ORACLE["species"] * 100, 2)

        return {
            "seed": seed_label,
            "version": "v10",
            "discovered": result,
            "errors": errors,
            "go": "GO" if go else "NO-GO",
            "failed_levels": failed_levels,
            "L_star": L_star,
            "K_species": K_species,
            "h_ISJ": round(h_ISJ, 6),
            "m_adaptive": round(m_v10, 4),
            "centers_K": centers_K,
            "n_signals": len(nmi_infl),
        }
    finally:
        msda_mod.RANKME_SPECIES = old_rankme


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 80, flush=True)
    print("MSDA v10 Cross-Backbone Analysis", flush=True)
    print(f"Date: {datetime.now().isoformat()}", flush=True)
    print(f"Oracle K: {ORACLE}", flush=True)
    print(f"GO criterion: O/F/G < 20% error", flush=True)
    print(f"Backbones: {list(BACKBONES.keys())}", flush=True)
    print("=" * 80, flush=True)

    all_results = {}

    for backbone_name, cfg in BACKBONES.items():
        print(f"\n{'=' * 60}", flush=True)
        print(f"BACKBONE: {backbone_name} ({cfg['description']})", flush=True)
        print(f"  Dim: {cfg['dim']}", flush=True)
        print(f"  Staircase dir: {cfg['staircase_dir']}", flush=True)
        print(f"{'=' * 60}", flush=True)

        results = []
        staircase_dir = cfg["staircase_dir"]

        for seed in SEEDS:
            npz_path = os.path.join(staircase_dir, cfg["staircase_template"].format(seed=seed))

            if not os.path.exists(npz_path):
                print(f"  WARNING: Missing staircase for seed {seed}: {npz_path}", flush=True)
                results.append({"seed": seed, "error": "missing_staircase", "go": "NO-GO"})
                continue

            data = np.load(npz_path)
            K = data["K"]
            nmi = data["nmi"]
            inp = data["inp"]

            # Get K_species from metadata if available, otherwise compute from staircase
            meta_path = npz_path.replace(".npz", "_meta.json")
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                K_species = meta.get("K_species", int(K.max()))
            else:
                # For DINOv3-7B staircases, K_species = 2646 (known RankMe)
                K_species = int(K.max()) + 1

            res = run_msda_v10_for_backbone(K, nmi, inp, seed, K_species)
            results.append(res)

            disc = res.get("discovered", {})
            err = res.get("errors", {})
            print(
                f"  Seed {seed}: L={res.get('L_star')}, K_sp={K_species}, "
                f"O={disc.get('order','?')} ({err.get('order','?')}%), "
                f"F={disc.get('family','?')} ({err.get('family','?')}%), "
                f"G={disc.get('genus','?')} ({err.get('genus','?')}%) "
                f"→ {res.get('go')}",
                flush=True,
            )

        # Aggregate
        valid = [r for r in results if "error" not in r or r.get("error") == "too_few_signals"]
        go_count = sum(1 for r in results if r.get("go") == "GO")
        total = len(results)

        print(f"\n  {backbone_name} GO rate: {go_count}/{total}", flush=True)

        for level in ["order", "family", "genus"]:
            errs = [r["errors"][level] for r in results
                    if "errors" in r and r["errors"].get(level) is not None]
            if errs:
                med, ci_lo, ci_hi = bootstrap_ci(errs)
                ci_str = f"[{ci_lo:.1f}, {ci_hi:.1f}]" if ci_lo is not None else "[N/A]"
                print(f"  {level:8s}: median={med:5.1f}% {ci_str}", flush=True)

        all_results[backbone_name] = {
            "description": cfg["description"],
            "dim": cfg["dim"],
            "go_rate": f"{go_count}/{total}",
            "results": results,
        }

    # ========================================================================
    # CROSS-BACKBONE COMPARISON TABLE
    # ========================================================================
    print(f"\n{'=' * 80}", flush=True)
    print("CROSS-BACKBONE COMPARISON", flush=True)
    print(f"{'=' * 80}", flush=True)
    print(f"{'Backbone':<15} {'Dim':>5} {'GO':>6} {'Order%':>8} {'Family%':>8} {'Genus%':>8} {'L':>3}", flush=True)
    print("-" * 60, flush=True)

    for backbone_name in BACKBONES:
        res_list = all_results[backbone_name]["results"]
        valid = [r for r in res_list if "errors" in r]
        go = sum(1 for r in res_list if r.get("go") == "GO")
        total = len(res_list)

        for level in ["order", "family", "genus"]:
            errs = [r["errors"][level] for r in valid if r["errors"].get(level) is not None]
            if errs:
                exec(f"med_{level} = np.median(errs)")
            else:
                exec(f"med_{level} = float('nan')")

        L_vals = [r["L_star"] for r in valid if r.get("L_star") is not None]
        L_mode = Counter(L_vals).most_common(1)[0][0] if L_vals else "?"

        order_errs = [r["errors"]["order"] for r in valid if r["errors"].get("order") is not None]
        family_errs = [r["errors"]["family"] for r in valid if r["errors"].get("family") is not None]
        genus_errs = [r["errors"]["genus"] for r in valid if r["errors"].get("genus") is not None]

        med_o = np.median(order_errs) if order_errs else float('nan')
        med_f = np.median(family_errs) if family_errs else float('nan')
        med_g = np.median(genus_errs) if genus_errs else float('nan')

        dim = BACKBONES[backbone_name]["dim"]
        print(f"{backbone_name:<15} {dim:>5} {go}/{total:>3} {med_o:>7.1f}% {med_f:>7.1f}% {med_g:>7.1f}%   {L_mode}", flush=True)

    # ========================================================================
    # KEY FINDING
    # ========================================================================
    print(f"\n{'=' * 80}", flush=True)
    print("KEY FINDINGS", flush=True)
    print(f"{'=' * 80}", flush=True)

    # Check if all backbones discover L=3
    all_L3 = True
    for backbone_name in BACKBONES:
        for r in all_results[backbone_name]["results"]:
            if r.get("L_star") is not None and r["L_star"] != 3:
                all_L3 = False
                break

    if all_L3:
        print("  ✓ ALL backbones discover L=3 (Order/Family/Genus) — MSDA is backbone-agnostic", flush=True)
    else:
        print("  ✗ L differs across backbones — MSDA may be backbone-dependent", flush=True)

    # Check GO rates
    for backbone_name in BACKBONES:
        go = sum(1 for r in all_results[backbone_name]["results"] if r.get("go") == "GO")
        total = len(all_results[backbone_name]["results"])
        if go < total:
            failed = [r for r in all_results[backbone_name]["results"] if r.get("go") != "GO"]
            print(f"  ! {backbone_name}: {total-go} NO-GO seeds — check failed levels", flush=True)

    # ========================================================================
    # SAVE
    # ========================================================================
    output = {
        "method": "MSDA_v10_cross_backbone",
        "date": datetime.now().isoformat(),
        "oracle_K": ORACLE,
        "seeds": SEEDS,
        "backbones": all_results,
    }

    output_file = f"{OUTPUT_DIR}/msda_v10_cross_backbone.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}", flush=True)


if __name__ == "__main__":
    main()
