#!/usr/bin/env python3
"""
Compute Wilcoxon signed-rank tests for 10-seed OC-UPGMA comparison.
DINOv3-7B vs BioCLIP-2, paired by seed.

Seeds 100-500 (new extension seeds).
"""
import json
import numpy as np
from scipy.stats import wilcoxon
from pathlib import Path

BASE = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings/10seed_extension")
SEEDS = [100, 200, 300, 400, 500]
LEVELS = ["order", "family", "genus", "species"]
METRICS = ["NMI", "ARI"]

# Load data
dinov3 = {}
bioclip2 = {}
for seed in SEEDS:
    with open(BASE / f"oc_upgma_pair_dinov3_7b_seed{seed}.json") as f:
        dinov3[seed] = json.load(f)
    with open(BASE / f"oc_upgma_pair_bioclip2_seed{seed}.json") as f:
        bioclip2[seed] = json.load(f)

results = {"description": "Wilcoxon signed-rank tests (DINOv3-7B > BioCLIP-2), 5 new seeds (100-500)", "seeds": SEEDS}

# Per-level tests
for metric in METRICS:
    results[metric] = {}
    for level in LEVELS:
        d_vals = np.array([dinov3[s]["levels"][level][metric] for s in SEEDS])
        b_vals = np.array([bioclip2[s]["levels"][level][metric] for s in SEEDS])
        diff = d_vals - b_vals

        stat, p = wilcoxon(diff, alternative='greater')
        z = (stat - len(diff) * (len(diff) + 1) / 4) / np.sqrt(len(diff) * (len(diff) + 1) * (2 * len(diff) + 1) / 24)
        r_effect = abs(z) / np.sqrt(len(diff))

        results[metric][level] = {
            "dinov3_7b_mean": float(np.mean(d_vals)),
            "dinov3_7b_std": float(np.std(d_vals)),
            "bioclip2_mean": float(np.mean(b_vals)),
            "bioclip2_std": float(np.std(b_vals)),
            "delta_mean": float(np.mean(diff)),
            "delta_std": float(np.std(diff)),
            "W_statistic": float(stat),
            "p_value": float(p),
            "Z": float(z),
            "effect_size_r": float(r_effect),
            "all_diffs_positive": bool(np.all(diff > 0)),
            "n_pairs": len(SEEDS),
        }

        print(f"{metric} {level:8s}: DINOv3={np.mean(d_vals):.3f}±{np.std(d_vals):.3f}  "
              f"BioCLIP2={np.mean(b_vals):.3f}±{np.std(b_vals):.3f}  "
              f"Δ={np.mean(diff):+.3f}  W={stat:.0f}  p={p:.4f}  r={r_effect:.2f}")

# Aggregate test (all levels × metrics pooled)
all_d = []
all_b = []
for metric in METRICS:
    for level in LEVELS:
        for s in SEEDS:
            all_d.append(dinov3[s]["levels"][level][metric])
            all_b.append(bioclip2[s]["levels"][level][metric])

all_diff = np.array(all_d) - np.array(all_b)
stat_agg, p_agg = wilcoxon(all_diff, alternative='greater')
z_agg = (stat_agg - len(all_diff) * (len(all_diff) + 1) / 4) / np.sqrt(len(all_diff) * (len(all_diff) + 1) * (2 * len(all_diff) + 1) / 24)
r_agg = abs(z_agg) / np.sqrt(len(all_diff))

results["aggregate"] = {
    "n_pairs": len(all_diff),
    "all_positive": bool(np.all(all_diff > 0)),
    "W_statistic": float(stat_agg),
    "p_value": float(p_agg),
    "Z": float(z_agg),
    "effect_size_r": float(r_agg),
}
print(f"\nAggregate ({len(all_diff)} pairs): W={stat_agg:.0f}  p={p_agg:.6f}  Z={z_agg:.2f}  r={r_agg:.2f}")
print(f"All differences positive: {np.all(all_diff > 0)}")

out = BASE / "wilcoxon_10seed_results_v1.json"
with open(out, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out}")
