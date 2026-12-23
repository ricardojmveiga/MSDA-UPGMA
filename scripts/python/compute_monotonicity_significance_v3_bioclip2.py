#!/usr/bin/env python3
"""
Experiment 1: Statistical Significance of Taxonomic Distance Monotonicity (v3)
==============================================================================
Vectorized implementation using pair-level bootstrap + species-level permutation.

FIX from v2: extract_species_from_path now correctly handles absolute paths
by taking the parent directory name (second-to-last path component).

Tests:
1. Bootstrap CIs (10,000 resamples) on mean cosine distance per taxonomic level
2. Bootstrap CIs on Cohen's d at each adjacent boundary
3. Permutation test (10,000): shuffle taxonomic labels, test monotonicity preservation
4. Overlap coefficient between adjacent distributions
5. "Is monotonicity preserved in every bootstrap resample?" test

Optimization: Precompute all ~3.2M pairwise distances and group labels as arrays,
then bootstrap by resampling indices within each group (vectorized numpy).

Author: Ricardo J. M. Veiga
"""

import numpy as np
import json
import os
import time
import csv
from pathlib import Path

# ============================================================================
# Configuration
# ============================================================================
BASE_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "bioclip2/bioclip2_embeddings_dinov3_order.npy")
PATHS_JSON = os.path.join(BASE_DIR, "dinov3_7b_ssl_v2.3_512px/paths.json")
TAXONOMY_CSV = os.path.join(BASE_DIR, "metadata/species_order_mapping_dual_taxonomy.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "metrics/results/monotonicity_significance_bioclip2")
REPORT_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/reports"

N_BOOTSTRAP = 10000
N_PERMUTATIONS = 10000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95


def load_taxonomy(csv_path):
    """Load taxonomy mapping from CSV."""
    taxonomy = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            taxonomy[row['Species']] = {
                'genus': row['Genus'],
                'family': row['Family_Updated'],
                'order': row['Order_BetancurR2017']
            }
    return taxonomy


def extract_species_from_path(path):
    """Extract species name from image path.

    Path format: <CRESCO8_ROOT>/.../images/Species Name/image_file.jpg
    Species is the parent directory (second-to-last component).
    """
    parts = Path(path).parts
    if len(parts) >= 2:
        return parts[-2]
    return path


def compute_species_centroids(embeddings, paths, taxonomy):
    """Compute L2-normalized species centroids."""
    print(f"Computing species centroids from {len(embeddings):,} embeddings...", flush=True)
    species_indices = {}
    unmatched = set()
    for i, path in enumerate(paths):
        sp = extract_species_from_path(path)
        if sp in taxonomy:
            if sp not in species_indices:
                species_indices[sp] = []
            species_indices[sp].append(i)
        else:
            unmatched.add(sp)

    if unmatched:
        print(f"  WARNING: {len(unmatched)} species names from paths not found in taxonomy", flush=True)
        if len(unmatched) <= 10:
            for u in sorted(unmatched):
                print(f"    - '{u}'", flush=True)

    species_names = sorted(species_indices.keys())
    n_sp = len(species_names)
    dim = embeddings.shape[1]
    centroids = np.zeros((n_sp, dim), dtype=np.float32)

    for idx, sp in enumerate(species_names):
        c = embeddings[species_indices[sp]].mean(axis=0)
        norm = np.linalg.norm(c)
        if norm > 0:
            c /= norm
        centroids[idx] = c

    print(f"  {n_sp} species, {dim}-dim centroids", flush=True)
    return centroids, species_names


def classify_pairs_vectorized(species_names, taxonomy):
    """Classify all pairs into 4 groups. Returns group_labels array (0-3).
    0=same_genus, 1=same_family, 2=same_order, 3=diff_order
    """
    n = len(species_names)

    # Build arrays of genus/family/order indices for fast comparison
    genus_map, family_map, order_map = {}, {}, {}
    genus_ids = np.zeros(n, dtype=np.int32)
    family_ids = np.zeros(n, dtype=np.int32)
    order_ids = np.zeros(n, dtype=np.int32)

    for i, sp in enumerate(species_names):
        tax = taxonomy[sp]
        g, fam, o = tax['genus'], tax['family'], tax['order']

        if g not in genus_map:
            genus_map[g] = len(genus_map)
        genus_ids[i] = genus_map[g]

        if fam not in family_map:
            family_map[fam] = len(family_map)
        family_ids[i] = family_map[fam]

        if o not in order_map:
            order_map[o] = len(order_map)
        order_ids[i] = order_map[o]

    # Get upper triangle indices
    triu_i, triu_j = np.triu_indices(n, k=1)
    n_pairs = len(triu_i)
    print(f"  {n_pairs:,} species pairs to classify", flush=True)

    # Classify each pair
    same_genus = genus_ids[triu_i] == genus_ids[triu_j]
    same_family = family_ids[triu_i] == family_ids[triu_j]
    same_order = order_ids[triu_i] == order_ids[triu_j]

    # Group labels: 0=same_genus, 1=same_family_diff_genus, 2=same_order_diff_family, 3=diff_order
    group_labels = np.full(n_pairs, 3, dtype=np.int8)
    group_labels[same_order & ~same_family] = 2
    group_labels[same_family & ~same_genus] = 1
    group_labels[same_genus] = 0

    for g in range(4):
        print(f"    Group {g}: {np.sum(group_labels == g):,} pairs", flush=True)

    return triu_i, triu_j, group_labels, genus_ids, family_ids, order_ids


def cohens_d(g1, g2):
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0.0
    m1, m2 = np.mean(g1), np.mean(g2)
    s1, s2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    sp = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    return (m2 - m1) / sp if sp > 0 else 0.0


def overlap_coefficient(g1, g2, n_bins=1000):
    if len(g1) == 0 or len(g2) == 0:
        return float('nan')
    lo = min(g1.min(), g2.min())
    hi = max(g1.max(), g2.max())
    if lo == hi:
        return 1.0
    bins = np.linspace(lo, hi, n_bins + 1)
    h1, _ = np.histogram(g1, bins=bins, density=True)
    h2, _ = np.histogram(g2, bins=bins, density=True)
    return float(np.sum(np.minimum(h1, h2)) * (bins[1] - bins[0]))


def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    print("=" * 70, flush=True)
    print("EXPERIMENT 1: Taxonomic Distance Monotonicity Significance (v3)", flush=True)
    print("=" * 70, flush=True)

    # --- Load data ---
    print("\n[1/8] Loading data...", flush=True)
    taxonomy = load_taxonomy(TAXONOMY_CSV)
    print(f"  Taxonomy: {len(taxonomy)} species", flush=True)

    with open(PATHS_JSON, 'r') as f:
        paths = json.load(f)
    print(f"  Paths: {len(paths):,} images", flush=True)

    # Debug: show first path and extracted species
    print(f"  Sample path: {paths[0]}", flush=True)
    print(f"  Extracted species: '{extract_species_from_path(paths[0])}'", flush=True)

    embeddings = np.load(EMBEDDINGS_PATH)
    print(f"  Embeddings: {embeddings.shape}", flush=True)

    # --- Compute centroids ---
    print("\n[2/8] Computing species centroids...", flush=True)
    centroids, species_names = compute_species_centroids(embeddings, paths, taxonomy)
    n_species = len(species_names)
    assert n_species > 100, f"Only {n_species} species matched — check path parsing!"
    del embeddings  # free ~6GB

    # --- Pairwise cosine distances ---
    print("\n[3/8] Computing pairwise cosine distances...", flush=True)
    # centroids are L2-normalized, so dot product = cosine similarity
    sim = centroids @ centroids.T
    np.clip(sim, -1.0, 1.0, out=sim)

    # --- Classify pairs ---
    print("\n[4/8] Classifying species pairs...", flush=True)
    triu_i, triu_j, group_labels, genus_ids, family_ids, order_ids = \
        classify_pairs_vectorized(species_names, taxonomy)

    # Extract distances for all pairs
    all_distances = 1.0 - sim[triu_i, triu_j]  # cosine distance
    del sim  # free memory

    # Group distances
    GROUP_NAMES = ['same_genus', 'same_family', 'same_order', 'diff_order']
    GROUP_LABELS = ['Same Genus', 'Same Family', 'Same Order', 'Different Order']
    group_dists = {g: all_distances[group_labels == g] for g in range(4)}

    # --- Observed statistics ---
    print("\n[5/8] Computing observed statistics...", flush=True)
    observed = {}
    for g in range(4):
        d = group_dists[g]
        observed[GROUP_NAMES[g]] = {
            'mean': float(np.mean(d)),
            'std': float(np.std(d)),
            'median': float(np.median(d)),
            'n_pairs': int(len(d)),
        }

    obs_means = [observed[GROUP_NAMES[g]]['mean'] for g in range(4)]
    obs_monotonic = all(obs_means[i] < obs_means[i+1] for i in range(3))

    # Cohen's d and overlap at boundaries
    boundary_names = ['genus_to_family', 'family_to_order', 'order_to_different']
    obs_cohens_d = {}
    obs_overlap = {}
    for b, name in enumerate(boundary_names):
        obs_cohens_d[name] = cohens_d(group_dists[b], group_dists[b+1])
        obs_overlap[name] = overlap_coefficient(group_dists[b], group_dists[b+1])

    print(f"\n  Observed means: {[f'{m:.4f}' for m in obs_means]}", flush=True)
    print(f"  Monotonic: {obs_monotonic}", flush=True)
    for name in boundary_names:
        print(f"  Cohen's d ({name}): {obs_cohens_d[name]:.4f}", flush=True)
    for name in boundary_names:
        print(f"  Overlap ({name}): {obs_overlap[name]:.4f}", flush=True)

    # ========================================================================
    # TEST 1: Pair-level Bootstrap CIs
    # ========================================================================
    print(f"\n[6/8] Pair-level bootstrap ({N_BOOTSTRAP:,} resamples)...", flush=True)
    t_boot = time.time()

    boot_means = np.zeros((N_BOOTSTRAP, 4))
    boot_cohens_d = np.zeros((N_BOOTSTRAP, 3))
    n_monotonic_boot = 0

    for b in range(N_BOOTSTRAP):
        if (b + 1) % 2000 == 0:
            el = time.time() - t_boot
            eta = el / (b+1) * (N_BOOTSTRAP - b - 1)
            print(f"  Bootstrap {b+1}/{N_BOOTSTRAP} ({el:.0f}s, ETA {eta:.0f}s)", flush=True)

        # Resample within each group
        for g in range(4):
            n_g = len(group_dists[g])
            idx = rng.integers(0, n_g, size=n_g)
            boot_sample = group_dists[g][idx]
            boot_means[b, g] = np.mean(boot_sample)

        # Recompute Cohen's d with bootstrap samples
        for bd in range(3):
            n_lo = len(group_dists[bd])
            n_hi = len(group_dists[bd+1])
            s_lo = group_dists[bd][rng.integers(0, n_lo, size=n_lo)]
            s_hi = group_dists[bd+1][rng.integers(0, n_hi, size=n_hi)]
            boot_cohens_d[b, bd] = cohens_d(s_lo, s_hi)

        # Check monotonicity
        if all(boot_means[b, i] < boot_means[b, i+1] for i in range(3)):
            n_monotonic_boot += 1

    boot_time = time.time() - t_boot
    mono_pct = n_monotonic_boot / N_BOOTSTRAP * 100
    print(f"  Done in {boot_time:.0f}s. Monotonicity: {n_monotonic_boot}/{N_BOOTSTRAP} ({mono_pct:.2f}%)", flush=True)

    # CIs
    alpha = (1 - CONFIDENCE_LEVEL) / 2
    boot_ci_means = {}
    for g in range(4):
        arr = boot_means[:, g]
        boot_ci_means[GROUP_NAMES[g]] = {
            'ci_lower': float(np.percentile(arr, alpha * 100)),
            'ci_upper': float(np.percentile(arr, (1 - alpha) * 100)),
            'boot_mean': float(np.mean(arr)),
            'boot_std': float(np.std(arr)),
        }

    boot_ci_cohens_d = {}
    for bd, name in enumerate(boundary_names):
        arr = boot_cohens_d[:, bd]
        boot_ci_cohens_d[name] = {
            'observed': obs_cohens_d[name],
            'ci_lower': float(np.percentile(arr, alpha * 100)),
            'ci_upper': float(np.percentile(arr, (1 - alpha) * 100)),
            'boot_mean': float(np.mean(arr)),
            'boot_std': float(np.std(arr)),
        }

    # Check non-overlapping CIs
    cis_non_overlap = True
    for g in range(3):
        up = boot_ci_means[GROUP_NAMES[g]]['ci_upper']
        lo = boot_ci_means[GROUP_NAMES[g+1]]['ci_lower']
        if up >= lo:
            cis_non_overlap = False
            print(f"  WARNING: CIs overlap at {GROUP_NAMES[g]} <-> {GROUP_NAMES[g+1]}", flush=True)

    print(f"\n  CIs non-overlapping: {cis_non_overlap}", flush=True)
    for g in range(4):
        r = boot_ci_means[GROUP_NAMES[g]]
        print(f"    {GROUP_LABELS[g]}: {obs_means[g]:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]", flush=True)
    print(f"  Cohen's d CIs:", flush=True)
    for name in boundary_names:
        r = boot_ci_cohens_d[name]
        print(f"    {name}: {r['observed']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]", flush=True)

    # ========================================================================
    # TEST 2: Permutation test (shuffle taxonomy labels)
    # ========================================================================
    print(f"\n[7/8] Permutation test ({N_PERMUTATIONS:,} permutations)...", flush=True)
    t_perm = time.time()

    n_monotonic_perm = 0
    perm_mean_diffs = np.zeros(N_PERMUTATIONS)  # diff_order - same_genus
    perm_all_means = np.zeros((N_PERMUTATIONS, 4))

    n_pairs = len(all_distances)

    for p in range(N_PERMUTATIONS):
        if (p + 1) % 1000 == 0:
            el = time.time() - t_perm
            eta = el / (p+1) * (N_PERMUTATIONS - p - 1)
            print(f"  Perm {p+1}/{N_PERMUTATIONS} ({el:.0f}s, ETA {eta:.0f}s)", flush=True)

        # Shuffle taxonomy independently: permute genus/family/order IDs among species
        perm_genus = rng.permutation(genus_ids)
        perm_family = rng.permutation(family_ids)
        perm_order = rng.permutation(order_ids)

        # Reclassify pairs under permuted labels
        p_same_genus = perm_genus[triu_i] == perm_genus[triu_j]
        p_same_family = perm_family[triu_i] == perm_family[triu_j]
        p_same_order = perm_order[triu_i] == perm_order[triu_j]

        p_labels = np.full(n_pairs, 3, dtype=np.int8)
        p_labels[p_same_order & ~p_same_family] = 2
        p_labels[p_same_family & ~p_same_genus] = 1
        p_labels[p_same_genus] = 0

        # Compute group means
        for g in range(4):
            mask = p_labels == g
            if np.any(mask):
                perm_all_means[p, g] = np.mean(all_distances[mask])

        # Check monotonicity
        if all(perm_all_means[p, i] < perm_all_means[p, i+1] for i in range(3)):
            n_monotonic_perm += 1

        perm_mean_diffs[p] = perm_all_means[p, 3] - perm_all_means[p, 0]

    perm_time = time.time() - t_perm
    print(f"  Done in {perm_time:.0f}s ({perm_time/60:.1f} min)", flush=True)

    # p-values
    obs_diff = obs_means[3] - obs_means[0]
    p_monotonicity = (n_monotonic_perm + 1) / (N_PERMUTATIONS + 1)
    p_diff = (np.sum(perm_mean_diffs >= obs_diff) + 1) / (N_PERMUTATIONS + 1)
    z_score = (obs_diff - np.mean(perm_mean_diffs)) / np.std(perm_mean_diffs) if np.std(perm_mean_diffs) > 0 else float('inf')

    print(f"\n  Monotonicity: {n_monotonic_perm}/{N_PERMUTATIONS} (p = {p_monotonicity:.6f})", flush=True)
    print(f"  Observed diff: {obs_diff:.4f}", flush=True)
    print(f"  Perm diff: {np.mean(perm_mean_diffs):.4f} +/- {np.std(perm_mean_diffs):.4f}", flush=True)
    print(f"  p-value (diff): {p_diff:.6f}", flush=True)
    print(f"  Z-score: {z_score:.2f}", flush=True)

    # ========================================================================
    # Compile and save
    # ========================================================================
    print(f"\n[8/8] Saving results...", flush=True)
    total_time = time.time() - t0

    results = {
        'experiment': 'Taxonomic Distance Monotonicity Statistical Significance v3',
        'date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'n_bootstrap': N_BOOTSTRAP,
            'n_permutations': N_PERMUTATIONS,
            'confidence_level': CONFIDENCE_LEVEL,
            'random_seed': RANDOM_SEED,
            'n_species': n_species,
            'n_total_pairs': int(len(all_distances)),
        },
        'observed': observed,
        'observed_monotonic': obs_monotonic,
        'observed_cohens_d': {k: float(v) for k, v in obs_cohens_d.items()},
        'observed_overlap': {k: float(v) for k, v in obs_overlap.items()},
        'bootstrap': {
            'mean_distance_ci': boot_ci_means,
            'cohens_d_ci': boot_ci_cohens_d,
            'monotonicity_preserved_pct': mono_pct,
            'n_monotonic': n_monotonic_boot,
            'cis_non_overlapping': cis_non_overlap,
            'time_s': boot_time,
        },
        'permutation_test': {
            'n_monotonic': n_monotonic_perm,
            'p_monotonicity': p_monotonicity,
            'observed_mean_diff': float(obs_diff),
            'perm_mean_diff_mean': float(np.mean(perm_mean_diffs)),
            'perm_mean_diff_std': float(np.std(perm_mean_diffs)),
            'p_mean_diff': p_diff,
            'z_score': z_score,
            'time_s': perm_time,
        },
        'total_time_s': total_time,
        'total_time_min': total_time / 60,
    }

    json_path = os.path.join(OUTPUT_DIR, 'monotonicity_significance_v3.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  JSON: {json_path}", flush=True)

    # Save arrays for figure generation
    npz_path = os.path.join(OUTPUT_DIR, 'bootstrap_arrays_v3.npz')
    np.savez_compressed(npz_path,
        boot_means=boot_means,
        boot_cohens_d=boot_cohens_d,
        perm_mean_diffs=perm_mean_diffs,
        perm_all_means=perm_all_means,
        group_distances_same_genus=group_dists[0],
        group_distances_same_family=group_dists[1],
        group_distances_same_order=group_dists[2],
        group_distances_diff_order=group_dists[3],
    )
    print(f"  NPZ: {npz_path}", flush=True)

    # Generate report
    report_path = os.path.join(REPORT_DIR, 'MonotonicitySignificance-v3-BioCLIP2.md')
    with open(report_path, 'w') as f:
        f.write("# Taxonomic Distance Monotonicity: Statistical Significance (v3)\n")
        f.write(f"**Date:** {time.strftime('%Y-%m-%d')}\n")
        f.write(f"**Model:** BioCLIP-2 CLS (768-dim, 224px)\n")
        f.write(f"**Species:** {n_species} | **Pairs:** {len(all_distances):,}\n")
        f.write(f"**Bootstrap:** {N_BOOTSTRAP:,} | **Permutations:** {N_PERMUTATIONS:,}\n\n")

        f.write("## Observed Monotonicity\n\n")
        f.write("| Relationship | Mean Cos Dist | 95% CI | N Pairs |\n")
        f.write("|-------------|--------------|--------|--------|\n")
        for g in range(4):
            o = observed[GROUP_NAMES[g]]
            ci = boot_ci_means[GROUP_NAMES[g]]
            f.write(f"| {GROUP_LABELS[g]} | **{o['mean']:.4f}** | [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}] | {o['n_pairs']:,} |\n")
        f.write(f"\n**Monotonic:** {obs_monotonic} | **All CIs non-overlapping:** {cis_non_overlap}\n\n")

        f.write("## Cohen's d Effect Sizes with 95% CIs\n\n")
        f.write("| Boundary | Cohen's d | 95% CI | Size |\n")
        f.write("|----------|----------|--------|------|\n")
        for name in boundary_names:
            r = boot_ci_cohens_d[name]
            sz = "Large" if r['observed'] >= 0.8 else "Medium" if r['observed'] >= 0.5 else "Small"
            f.write(f"| {name} | **{r['observed']:.4f}** | [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}] | {sz} |\n")

        f.write(f"\n## Overlap Coefficients\n\n")
        f.write("| Boundary | Overlap |\n")
        f.write("|----------|--------|\n")
        for name in boundary_names:
            f.write(f"| {name} | {obs_overlap[name]:.4f} |\n")

        f.write(f"\n## Bootstrap ({N_BOOTSTRAP:,} resamples)\n\n")
        f.write(f"- Monotonicity preserved: **{n_monotonic_boot}/{N_BOOTSTRAP} ({mono_pct:.2f}%)**\n")
        f.write(f"- Time: {boot_time:.0f}s\n\n")

        f.write(f"## Permutation Test ({N_PERMUTATIONS:,} permutations)\n\n")
        f.write(f"- Monotonicity under null: {n_monotonic_perm}/{N_PERMUTATIONS}\n")
        f.write(f"- **p-value (monotonicity): {p_monotonicity:.6f}**\n")
        f.write(f"- **p-value (mean diff): {p_diff:.6f}**\n")
        f.write(f"- **Z-score: {z_score:.2f}**\n")
        f.write(f"- Time: {perm_time:.0f}s\n\n")

        verdict = "PASS" if (p_monotonicity < 0.001) and cis_non_overlap and mono_pct > 99 else "REVIEW"
        f.write(f"## Verdict: **{verdict}**\n\n")
        f.write(f"Total time: {total_time:.0f}s ({total_time/60:.1f} min)\n")

    print(f"  Report: {report_path}", flush=True)

    # Print summary
    print("\n" + "=" * 70, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 70, flush=True)
    print(f"  Observed monotonicity: {obs_monotonic}", flush=True)
    print(f"  Bootstrap monotonicity: {mono_pct:.2f}%", flush=True)
    print(f"  Permutation p-value (monotonicity): {p_monotonicity:.6f}", flush=True)
    print(f"  Permutation p-value (mean diff): {p_diff:.6f}", flush=True)
    print(f"  Z-score: {z_score:.2f}", flush=True)
    print(f"  All CIs non-overlapping: {cis_non_overlap}", flush=True)
    print(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)", flush=True)
    print("=" * 70, flush=True)


if __name__ == '__main__':
    main()
