#!/usr/bin/env python3
"""
n_sigma Sensitivity Sweep v2 - uses the ORIGINAL v10 pipeline (not reimplemented).

Monkey-patches N_SIGMA in msda_v10_data_driven and re-runs the v10 pipeline
for each n_sigma value across all 25 seeds.

Usage:
    python3 nsigma_sensitivity_sweep_v2.py

Output:
    msda_results/nsigma_sensitivity_sweep_v2.json
"""

import json
import os
import sys
import time
import importlib
import numpy as np
from typing import Dict, List, Any

# ============================================================================
# Paths
# ============================================================================
BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
RESULTS_DIR = os.path.join(BASE, "msda_results")
sys.path.insert(0, os.path.join(BASE, "scripts"))

# Import the original v10 module
import msda_v10_data_driven as msda

# Staircase paths (same as original)
ORIGINAL_NPZ_TEMPLATE = os.path.join(BASE, "hadak_v10_0_1_results/hadak_v10_0_1_staircase_seed{seed}.npz")
ORIGINAL_SEEDS = [42, 123, 456, 789, 2024]
MULTISEED_NPZ_TEMPLATE = os.path.join(BASE, "hadak_v10_0_1_results/multiseed/staircase_seed{seed}.npz")
NEW_SEEDS = list(range(100, 120))

# Oracle K
ORACLE = {"order": 68, "family": 252, "genus": 982, "species": 2540}

# Sweep values
N_SIGMA_VALUES = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

OUTPUT = os.path.join(RESULTS_DIR, "nsigma_sensitivity_sweep_v2.json")


def load_all_staircases():
    """Load all 25 staircase file paths."""
    files = []
    for seed in ORIGINAL_SEEDS:
        path = ORIGINAL_NPZ_TEMPLATE.format(seed=seed)
        if os.path.exists(path):
            files.append((seed, path))
        else:
            print(f"  WARNING: Missing original seed {seed}")
    for seed in NEW_SEEDS:
        path = MULTISEED_NPZ_TEMPLATE.format(seed=seed)
        if os.path.exists(path):
            files.append((seed, path))
        else:
            print(f"  WARNING: Missing multiseed {seed}")
    return files


def run_v10_with_nsigma(K, nmi, inp, seed_label, n_sigma):
    """
    Run the ORIGINAL v10 pipeline with a specific n_sigma value.

    This monkey-patches the module-level N_SIGMA and also patches compute_m_isj
    to use the specified n_sigma.
    """
    # Monkey-patch the module constant
    original_nsigma = msda.N_SIGMA
    msda.N_SIGMA = n_sigma

    # Also need to patch compute_m_isj since it uses n_sigma as default arg
    # The original function signature is: compute_m_isj(positions, n_sigma=N_SIGMA)
    # But the default is evaluated at definition time, so we need to call it explicitly

    K = K.astype(float)
    nmi = nmi.astype(float)
    inp = inp.astype(float)

    # Stage 0: Signal extraction (unchanged by n_sigma)
    nmi_infl, nmi_d2, inp_d1 = msda.extract_all_signals(K, nmi, inp)
    all_signals = [("nmi_infl", nmi_infl), ("nmi_d2", nmi_d2), ("inp_d1", inp_d1)]

    if len(nmi_infl) < 9:
        msda.N_SIGMA = original_nsigma
        return {"seed": seed_label, "version": "v10", "error": "too_few_signals", "go": "NO-GO"}

    positions = np.array([np.log(x[0]) for x in nmi_infl])

    # P1: Elbow L-discovery (unchanged by n_sigma)
    L_star, L_diag = msda.discover_L_elbow(positions)

    # P3: ISJ bandwidth - HERE we pass n_sigma explicitly
    h_ISJ, m_v10, m_diag = msda.compute_m_isj(positions, n_sigma=n_sigma)

    if m_v10 is None:
        # Fallback
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=L_star, random_state=42, n_init=10)
        km.fit(positions.reshape(-1, 1))
        centers = sorted(km.cluster_centers_.ravel())
        centers_K = [int(round(np.exp(c))) for c in centers]
        spacings = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
        m_v10 = float(np.exp(msda.ALPHA_V9 * np.mean(spacings))) if spacings else 2.0
    else:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=L_star, random_state=42, n_init=10)
        km.fit(positions.reshape(-1, 1))
        centers = sorted(km.cluster_centers_.ravel())
        centers_K = [int(round(np.exp(c))) for c in centers]

    # Cascaded window refinement
    result, refinement_diag = msda.refine_with_windows(all_signals, centers_K, m_v10)

    # Evaluate against oracle
    discovered = result
    errors = {}
    go = True
    for level in ["order", "family", "genus"]:
        if discovered.get(level) is not None:
            err = abs(discovered[level] - ORACLE[level]) / ORACLE[level] * 100
            errors[level] = round(err, 2)
            if err > 20:
                go = False
        else:
            errors[level] = None
            go = False

    # Restore
    msda.N_SIGMA = original_nsigma

    return {
        "seed": seed_label,
        "n_sigma": n_sigma,
        "discovered": discovered,
        "errors": errors,
        "go": "GO" if go else "NO-GO",
        "L_star": L_star,
        "m_adaptive": round(m_v10, 4) if m_v10 else None,
        "h_ISJ": round(h_ISJ, 6) if h_ISJ else None,
        "centers_K": centers_K,
    }


def main():
    print("=" * 72, flush=True)
    print("n_sigma SENSITIVITY SWEEP v2 — ORIGINAL v10 PIPELINE", flush=True)
    print(f"Sweep: n_sigma = {N_SIGMA_VALUES}", flush=True)
    print(f"Oracle K: {ORACLE}", flush=True)
    print(f"GO threshold: 20%", flush=True)
    print("=" * 72, flush=True)

    staircase_files = load_all_staircases()
    print(f"\nLoaded {len(staircase_files)} staircases", flush=True)

    all_results = {}
    t_start = time.time()

    for n_sigma in N_SIGMA_VALUES:
        print(f"\n{'—' * 60}", flush=True)
        print(f"n_sigma = {n_sigma}", flush=True)
        print(f"{'—' * 60}", flush=True)

        seed_results = []
        go_count = 0
        errors_by_level = {"order": [], "family": [], "genus": []}

        for seed, fpath in staircase_files:
            data = np.load(fpath)
            K_arr = data["K"]
            nmi_arr = data["nmi"]
            inp_arr = data["inp"]

            res = run_v10_with_nsigma(K_arr, nmi_arr, inp_arr, seed, n_sigma)
            seed_results.append(res)

            if res.get("go") == "GO":
                go_count += 1
            for level in ["order", "family", "genus"]:
                if level in res.get("errors", {}) and res["errors"][level] is not None:
                    errors_by_level[level].append(res["errors"][level])

        n_valid = len([r for r in seed_results if "error" not in r])
        go_rate = go_count / n_valid if n_valid > 0 else 0

        medians = {}
        for level in ["order", "family", "genus"]:
            if errors_by_level[level]:
                medians[level] = round(float(np.median(errors_by_level[level])), 2)

        m_values = [r["m_adaptive"] for r in seed_results if r.get("m_adaptive") is not None]
        m_mean = round(float(np.mean(m_values)), 4) if m_values else 0
        m_std = round(float(np.std(m_values)), 4) if m_values else 0

        h_values = [r["h_ISJ"] for r in seed_results if r.get("h_ISJ") is not None]
        h_mean = round(float(np.mean(h_values)), 6) if h_values else 0

        L_values = [r["L_star"] for r in seed_results if "L_star" in r]
        L_counter = {}
        for L in L_values:
            L_counter[L] = L_counter.get(L, 0) + 1

        summary = {
            "n_sigma": n_sigma,
            "n_total": len(staircase_files),
            "n_valid": n_valid,
            "go_count": go_count,
            "go_rate": round(go_rate, 4),
            "median_errors": medians,
            "m_mean": m_mean,
            "m_std": m_std,
            "h_ISJ_mean": h_mean,
            "L_distribution": L_counter,
            "per_seed": seed_results,
        }
        all_results[str(n_sigma)] = summary

        print(f"  GO: {go_count}/{n_valid} ({go_rate*100:.0f}%)", flush=True)
        print(f"  Median errors: O={medians.get('order', '?')}%, "
              f"F={medians.get('family', '?')}%, "
              f"G={medians.get('genus', '?')}%", flush=True)
        print(f"  m = {m_mean} ± {m_std}, h_ISJ = {h_mean}", flush=True)
        print(f"  L distribution: {L_counter}", flush=True)

    elapsed = time.time() - t_start

    # Summary table
    print(f"\n{'=' * 72}", flush=True)
    print("SUMMARY TABLE", flush=True)
    print(f"{'=' * 72}", flush=True)
    print(f"{'n_sig':>6} {'GO':>8} {'GO%':>6} {'O_err':>7} {'F_err':>7} {'G_err':>7} "
          f"{'m_mean':>8} {'h_ISJ':>8} {'L_dist':>15}", flush=True)
    print("-" * 80, flush=True)

    for ns in N_SIGMA_VALUES:
        s = all_results[str(ns)]
        go_str = f"{s['go_count']}/{s['n_valid']}"
        go_pct = f"{s['go_rate']*100:.0f}%"
        o_err = f"{s['median_errors'].get('order', '?')}%"
        f_err = f"{s['median_errors'].get('family', '?')}%"
        g_err = f"{s['median_errors'].get('genus', '?')}%"
        print(f"{ns:>6.1f} {go_str:>8} {go_pct:>6} {o_err:>7} {f_err:>7} {g_err:>7} "
              f"{s['m_mean']:>8.3f} {s['h_ISJ_mean']:>8.4f} {str(s['L_distribution']):>15}", flush=True)

    # Verdict
    go_rates = [all_results[str(ns)]["go_rate"] for ns in N_SIGMA_VALUES]
    min_go = min(go_rates)
    max_go = max(go_rates)
    go_at_5 = all_results["5.0"]["go_rate"]

    print(f"\n{'=' * 72}", flush=True)
    print("VERDICT", flush=True)
    print(f"{'=' * 72}", flush=True)
    print(f"  GO rate range: {min_go*100:.0f}% — {max_go*100:.0f}%", flush=True)
    print(f"  GO at n_sigma=5: {go_at_5*100:.0f}%", flush=True)

    if min_go >= 0.80:
        verdict = "BROAD PLATEAU"
        print(f"  VERDICT: {verdict} — n_sigma is a UNIVERSAL constant (all >= 80%)", flush=True)
    elif max_go >= 0.80 and min_go >= 0.60:
        verdict = "MODERATE ROBUSTNESS"
        print(f"  VERDICT: {verdict} — n_sigma has moderate sensitivity", flush=True)
    elif max_go >= 0.80:
        verdict = "NARROW PEAK"
        print(f"  VERDICT: {verdict} — n_sigma is dataset-specific", flush=True)
    else:
        verdict = "NO WORKING VALUE"
        print(f"  VERDICT: {verdict} — implementation may have a bug", flush=True)

    # Save
    output_data = {
        "experiment": "nsigma_sensitivity_sweep_v2",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_sigma_values": N_SIGMA_VALUES,
        "oracle_K": ORACLE,
        "go_threshold": 0.20,
        "n_seeds": len(staircase_files),
        "elapsed_s": round(elapsed, 1),
        "results": all_results,
        "verdict": {
            "type": verdict,
            "go_rates": {str(ns): all_results[str(ns)]["go_rate"] for ns in N_SIGMA_VALUES},
            "min_go": min_go,
            "max_go": max_go,
        }
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nSaved: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
