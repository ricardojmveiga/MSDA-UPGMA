#!/usr/bin/env python3
"""
MSDA v10 Component Ablation Study
===================================

Tests the contribution of each data-driven component in MSDA v10:

  Full v10:     Elbow L-discovery (P1) + ISJ bandwidth (P3)
  Ablation A:   Fixed L=3          + ISJ bandwidth       → removes P1
  Ablation B:   Elbow L-discovery  + Fixed α=2/3 bandwidth → removes P3
  Ablation C:   Fixed L=3          + Fixed α=2/3 bandwidth → removes both (≈ v9)

Uses existing DINOv3-7B staircases (25 seeds: 5 original + 20 multiseed).
No staircase generation needed - reads NPZ files directly.

Output: msda_results/msda_v10_ablation_v1.json

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import numpy as np
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from collections import Counter

# Import MSDA v10 core functions
sys.path.insert(0, str(Path(__file__).parent))
from msda_v10_data_driven import (
    extract_all_signals,
    discover_L_elbow,
    compute_m_isj,
    compute_m_v9,
    refine_with_windows,
    bootstrap_ci,
    pool_signals_in_range,
    detect_inp_transitions,
    weighted_geo_mean,
    SIGMAS,
    N_SIGMA,
    ALPHA_V9,
    RANKME_SPECIES,
    ORACLE,
    ORIGINAL_SEEDS,
    ORIGINAL_NPZ_TEMPLATE,
    NEW_SEEDS,
    NEW_NPZ_TEMPLATE,
)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
OUTPUT_DIR = f"{BASE}/msda_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

VARIANTS = ["Full_v10", "Ablation_A_fixedL", "Ablation_B_fixedBW", "Ablation_C_both"]
LEVEL_NAMES = ["order", "family", "genus", "species"]
GO_THRESHOLD = 0.20  # 20% error


# ============================================================================
# ABLATION PIPELINE VARIANTS
# ============================================================================

def run_full_v10(K, nmi, inp, seed_label):
    """Full MSDA v10: Elbow L + ISJ bandwidth."""
    from sklearn.cluster import KMeans as SKKMeans

    nmi_infl, nmi_d2, inp_d1 = extract_all_signals(K, nmi, inp)
    all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

    if len(nmi_infl) < 9:
        return {"seed": seed_label, "variant": "Full_v10", "error": "too_few_signals"}

    positions = np.array([np.log(x[0]) for x in nmi_infl])

    # P1: Elbow L-discovery
    L_star, L_diag = discover_L_elbow(positions)

    # P3: ISJ bandwidth
    h_ISJ, m_v10, _ = compute_m_isj(positions)
    if m_v10 is None:
        return {"seed": seed_label, "variant": "Full_v10", "error": "isj_unavailable"}

    # K-means centers
    km = SKKMeans(n_clusters=L_star, random_state=42, n_init=10)
    km.fit(positions.reshape(-1, 1))
    centers = sorted(km.cluster_centers_.ravel())
    centers_K = [int(round(np.exp(c))) for c in centers]

    # Refine
    results, _ = refine_with_windows(all_signals, centers_K, m_v10, k_species=RANKME_SPECIES)

    return _format_result(seed_label, "Full_v10", L_star, results, h_ISJ=h_ISJ, m=m_v10)


def run_ablation_A(K, nmi, inp, seed_label):
    """Ablation A: Fixed L=3 + ISJ bandwidth (removes P1: Elbow L-discovery)."""
    from sklearn.cluster import KMeans as SKKMeans

    nmi_infl, nmi_d2, inp_d1 = extract_all_signals(K, nmi, inp)
    all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

    if len(nmi_infl) < 9:
        return {"seed": seed_label, "variant": "Ablation_A_fixedL", "error": "too_few_signals"}

    positions = np.array([np.log(x[0]) for x in nmi_infl])

    # ABLATED: Fixed L=3 instead of Elbow
    L_star = 3

    # P3: ISJ bandwidth (unchanged)
    h_ISJ, m_v10, _ = compute_m_isj(positions)
    if m_v10 is None:
        return {"seed": seed_label, "variant": "Ablation_A_fixedL", "error": "isj_unavailable"}

    km = SKKMeans(n_clusters=L_star, random_state=42, n_init=10)
    km.fit(positions.reshape(-1, 1))
    centers = sorted(km.cluster_centers_.ravel())
    centers_K = [int(round(np.exp(c))) for c in centers]

    results, _ = refine_with_windows(all_signals, centers_K, m_v10, k_species=RANKME_SPECIES)

    return _format_result(seed_label, "Ablation_A_fixedL", L_star, results, h_ISJ=h_ISJ, m=m_v10)


def run_ablation_B(K, nmi, inp, seed_label):
    """Ablation B: Elbow L + Fixed α=2/3 bandwidth (removes P3: ISJ bandwidth)."""
    from sklearn.cluster import KMeans as SKKMeans

    nmi_infl, nmi_d2, inp_d1 = extract_all_signals(K, nmi, inp)
    all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

    if len(nmi_infl) < 9:
        return {"seed": seed_label, "variant": "Ablation_B_fixedBW", "error": "too_few_signals"}

    positions = np.array([np.log(x[0]) for x in nmi_infl])

    # P1: Elbow L-discovery (unchanged)
    L_star, L_diag = discover_L_elbow(positions)

    # ABLATED: Fixed α=2/3 bandwidth instead of ISJ
    km = SKKMeans(n_clusters=L_star, random_state=42, n_init=10)
    km.fit(positions.reshape(-1, 1))
    centers = sorted(km.cluster_centers_.ravel())

    # Compute v9-style bandwidth: m = exp(α × mean_spacing)
    if len(centers) > 1:
        spacings = np.diff(centers)
        mean_spacing = float(np.mean(spacings))
        m_v9 = float(np.exp(ALPHA_V9 * mean_spacing))
    else:
        m_v9 = float(np.exp(1.0))

    centers_K = [int(round(np.exp(c))) for c in centers]
    results, _ = refine_with_windows(all_signals, centers_K, m_v9, k_species=RANKME_SPECIES)

    return _format_result(seed_label, "Ablation_B_fixedBW", L_star, results, m=m_v9)


def run_ablation_C(K, nmi, inp, seed_label):
    """Ablation C: Fixed L=3 + Fixed α=2/3 bandwidth (removes both - ≈ v9)."""
    from sklearn.cluster import KMeans as SKKMeans

    nmi_infl, nmi_d2, inp_d1 = extract_all_signals(K, nmi, inp)
    all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

    if len(nmi_infl) < 9:
        return {"seed": seed_label, "variant": "Ablation_C_both", "error": "too_few_signals"}

    positions = np.array([np.log(x[0]) for x in nmi_infl])

    # ABLATED: Fixed L=3
    L_star = 3

    km = SKKMeans(n_clusters=L_star, random_state=42, n_init=10)
    km.fit(positions.reshape(-1, 1))
    centers = sorted(km.cluster_centers_.ravel())

    # ABLATED: Fixed α=2/3 bandwidth
    if len(centers) > 1:
        spacings = np.diff(centers)
        mean_spacing = float(np.mean(spacings))
        m_v9 = float(np.exp(ALPHA_V9 * mean_spacing))
    else:
        m_v9 = float(np.exp(1.0))

    centers_K = [int(round(np.exp(c))) for c in centers]
    results, _ = refine_with_windows(all_signals, centers_K, m_v9, k_species=RANKME_SPECIES)

    return _format_result(seed_label, "Ablation_C_both", L_star, results, m=m_v9)


# ============================================================================
# HELPERS
# ============================================================================

def _format_result(seed_label, variant, L_star, results, h_ISJ=None, m=None):
    """Format pipeline output into standard result dict."""
    out = {
        "seed": seed_label,
        "variant": variant,
        "L_star": int(L_star),
        "m": float(m) if m is not None else None,
        "h_ISJ": float(h_ISJ) if h_ISJ is not None else None,
        "levels": {},
    }

    # Extract K estimates from results dict (refine_with_windows returns named keys)
    discovered_K = {}
    if isinstance(results, dict):
        for level_name in LEVEL_NAMES:
            if level_name in results and results[level_name] is not None:
                discovered_K[level_name] = results[level_name]

    # Species always uses RANKME anchor
    discovered_K["species"] = RANKME_SPECIES

    # Compute errors
    go_all = True
    for level_name in LEVEL_NAMES:
        oracle_k = ORACLE[level_name]
        if level_name in discovered_K and discovered_K[level_name] is not None:
            k_disc = float(discovered_K[level_name])
            error_pct = abs(k_disc - oracle_k) / oracle_k * 100
            go = error_pct < GO_THRESHOLD * 100
            if not go:
                go_all = False
            out["levels"][level_name] = {
                "K_discovered": k_disc,
                "K_oracle": oracle_k,
                "error_pct": round(error_pct, 2),
                "go": go,
            }
        else:
            out["levels"][level_name] = {
                "K_discovered": None,
                "K_oracle": oracle_k,
                "error_pct": None,
                "go": False,
            }
            go_all = False

    out["go_all"] = go_all
    return out


def load_staircase(seed):
    """Load staircase NPZ for a given seed."""
    if seed in ORIGINAL_SEEDS:
        path = ORIGINAL_NPZ_TEMPLATE.format(seed=seed)
    else:
        path = NEW_NPZ_TEMPLATE.format(seed=seed)

    if not os.path.exists(path):
        print(f"  WARNING: Staircase not found: {path}")
        return None, None, None

    data = np.load(path)
    K = data["K"].astype(float)
    nmi = data["nmi"].astype(float)
    inp = data["inp"].astype(float)
    return K, nmi, inp


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("MSDA v10 Component Ablation Study")
    print(f"Date: {datetime.now().isoformat()}")
    print(f"Variants: {VARIANTS}")
    print(f"Seeds: {len(ORIGINAL_SEEDS) + len(NEW_SEEDS)} total")
    print(f"Oracle K: {ORACLE}")
    print("=" * 70)

    all_seeds = ORIGINAL_SEEDS + NEW_SEEDS
    all_results = {v: [] for v in VARIANTS}
    pipeline_funcs = {
        "Full_v10": run_full_v10,
        "Ablation_A_fixedL": run_ablation_A,
        "Ablation_B_fixedBW": run_ablation_B,
        "Ablation_C_both": run_ablation_C,
    }

    for seed in all_seeds:
        K, nmi, inp = load_staircase(seed)
        if K is None:
            continue

        print(f"\n--- Seed {seed} ---")
        for variant_name, func in pipeline_funcs.items():
            try:
                result = func(K, nmi, inp, seed_label=seed)
                all_results[variant_name].append(result)

                if "error" not in result:
                    errors = [result["levels"].get(l, {}).get("error_pct", "N/A")
                              for l in LEVEL_NAMES]
                    go_str = "GO" if result.get("go_all", False) else "NO-GO"
                    print(f"  {variant_name:25s}: errors={errors}  {go_str}")
                else:
                    print(f"  {variant_name:25s}: ERROR - {result['error']}")
            except Exception as e:
                print(f"  {variant_name:25s}: EXCEPTION - {e}")
                all_results[variant_name].append({
                    "seed": seed, "variant": variant_name, "error": str(e)
                })

    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    summary = {}
    for variant_name in VARIANTS:
        results = [r for r in all_results[variant_name] if "error" not in r]
        n_total = len(all_results[variant_name])
        n_valid = len(results)
        n_go = sum(1 for r in results if r.get("go_all", False))

        level_errors = {l: [] for l in LEVEL_NAMES}
        level_go = {l: 0 for l in LEVEL_NAMES}

        for r in results:
            for l in LEVEL_NAMES:
                if l in r.get("levels", {}):
                    err = r["levels"][l].get("error_pct")
                    if err is not None:
                        level_errors[l].append(err)
                        if r["levels"][l].get("go", False):
                            level_go[l] += 1

        variant_summary = {
            "n_total": n_total,
            "n_valid": n_valid,
            "n_go_all": n_go,
            "go_rate_all": f"{n_go}/{n_valid}" if n_valid > 0 else "0/0",
        }

        for l in LEVEL_NAMES:
            errs = level_errors[l]
            if errs:
                variant_summary[f"{l}_median_error"] = round(float(np.median(errs)), 2)
                variant_summary[f"{l}_mean_error"] = round(float(np.mean(errs)), 2)
                variant_summary[f"{l}_go_rate"] = f"{level_go[l]}/{len(errs)}"
            else:
                variant_summary[f"{l}_median_error"] = None
                variant_summary[f"{l}_mean_error"] = None
                variant_summary[f"{l}_go_rate"] = "0/0"

        summary[variant_name] = variant_summary

        print(f"\n{variant_name}:")
        print(f"  GO rate (all levels): {variant_summary['go_rate_all']}")
        for l in LEVEL_NAMES:
            med = variant_summary[f"{l}_median_error"]
            go = variant_summary[f"{l}_go_rate"]
            print(f"  {l:10s}: median error {med}%  GO {go}")

    # Component contribution analysis
    print("\n" + "-" * 40)
    print("Component Contribution (delta from Full v10):")
    full_go = summary.get("Full_v10", {}).get("n_go_all", 0)
    for variant_name in VARIANTS[1:]:
        var_go = summary.get(variant_name, {}).get("n_go_all", 0)
        delta = full_go - var_go
        print(f"  Removing {'P1 (Elbow L)' if 'fixedL' in variant_name else 'P3 (ISJ bw)' if 'fixedBW' in variant_name else 'both'}: "
              f"GO {full_go} → {var_go} (Δ = {delta})")

    # ========================================================================
    # SAVE
    # ========================================================================
    output = {
        "metadata": {
            "script": "msda_v10_ablation_v1.py",
            "date": datetime.now().isoformat(),
            "n_seeds": len(all_seeds),
            "oracle_K": ORACLE,
            "rankme_species": RANKME_SPECIES,
            "go_threshold_pct": GO_THRESHOLD * 100,
            "variants": VARIANTS,
        },
        "summary": summary,
        "per_seed": {v: all_results[v] for v in VARIANTS},
    }

    output_path = os.path.join(OUTPUT_DIR, "msda_v10_ablation_v1.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
