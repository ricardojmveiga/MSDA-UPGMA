#!/usr/bin/env python3
"""
224px Resolution Control v2: Resume from v1 partial results
============================================================

v1 (job <JOB>) hit 24h time limit. Completed stages:
  - Stage 2: RankMe = 2751.1
  - Stage 3: kNN-1 accuracy = 84.70% (took 11h!)
  - Stage 4 partial: K-Means Order/Family/Genus done, Species killed

v2 resumes from Species K-Means + OC-UPGMA + MSDA + Monotonicity.
Hardcodes v1 results in the output JSON.

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import json
import os
import sys
import time
import warnings
import gc
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

warnings.filterwarnings("ignore")

# ============================================================================
# PATHS
# ============================================================================

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
SCRIPTS_DIR = f"{BASE}/00_embeddings/scripts"

EMBEDDINGS_PATH = f"{BASE}/224px_resolution_control/cls_embeddings_224px.npy"
PATHS_JSON      = f"{BASE}/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
MAPPING_CSV     = f"{BASE}/00_embeddings/metadata/species_order_mapping_dual_taxonomy.csv"

LEAN_SCRIPT     = f"{SCRIPTS_DIR}/generate_staircase_lean.py"
VENV_PYTHON     = "<CRESCO8_ROOT>/PFS/ltmp/venv_pytorch29_xpu/bin/python3"

STAIRCASE_DIR   = Path(f"{BASE}/224px_resolution_control/staircases")
OUTPUT_JSON     = Path(f"{BASE}/224px_resolution_control/eval_224px_v2.json")

STAIRCASE_DIR.mkdir(exist_ok=True)

# ============================================================================
# CONFIGURATION
# ============================================================================

SEEDS    = [42, 123, 456, 789, 2024]
ORACLE_K = {"order": 68, "family": 252, "genus": 982, "species": 2540}
K_MICRO  = 5000

N_BOOTSTRAP    = 10000
N_PERMUTATIONS = 10000

# ============================================================================
# V1 HARDCODED RESULTS (from job <JOB>)
# ============================================================================

V1_RESULTS = {
    "rankme": 2751.1,
    "knn": {
        "k": 1,
        "knn1_species_accuracy_pct": 84.70,
        "pct_self_first": 100.0,
        "faiss_version": "1.13.2",
    },
    "kmeans_completed": {
        "order": {
            "K": 68, "nmi_mean": 0.5423, "nmi_std": 0.0024,
            "ari_mean": 0.1726, "ari_std": 0.0033,
        },
        "family": {
            "K": 252, "nmi_mean": 0.5901, "nmi_std": 0.0015,
            "ari_mean": 0.0946, "ari_std": 0.0010,
        },
        "genus": {
            "K": 982, "nmi_mean": 0.6435, "nmi_std": 0.0008,
            "ari_mean": 0.0750, "ari_std": 0.0019,
        },
    },
}

REF_512PX = {"order": 0.562, "family": 0.608, "genus": 0.663, "species": 0.708}
REF_BIOCLIP2 = {"order": 0.381, "family": 0.522, "genus": 0.633, "species": 0.679}


# ============================================================================
# UTILITIES
# ============================================================================

def section(title):
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}", flush=True)

def elapsed(t0):
    return f"{time.time() - t0:.1f}s"

def cohens_d(g1, g2):
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0.0
    m1, m2 = np.mean(g1), np.mean(g2)
    s1, s2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    sp = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    return float((m2 - m1) / sp) if sp > 0 else 0.0


# ============================================================================
# STAGE 1: LOAD EMBEDDINGS + TAXONOMY (same as v1)
# ============================================================================

section("STAGE 1: Load Embeddings + Taxonomy")
t_global = time.time()

print(f"Loading 224px embeddings from:\n  {EMBEDDINGS_PATH}", flush=True)
embeddings = np.load(EMBEDDINGS_PATH)
print(f"  Shape: {embeddings.shape}  dtype: {embeddings.dtype}", flush=True)

assert embeddings.shape == (391374, 4096)

# L2-normalize
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings = embeddings / np.clip(norms, 1e-8, None)
print(f"  L2-normalized. Mean norm: {np.linalg.norm(embeddings, axis=1).mean():.4f}", flush=True)

# Load taxonomy
with open(PATHS_JSON) as f:
    paths = json.load(f)
assert len(paths) == 391374

species_labels = [os.path.basename(os.path.dirname(p)) for p in paths]

mapping = pd.read_csv(MAPPING_CSV)
species_to_order  = dict(zip(mapping["Species"], mapping["Order_BetancurR2017"]))
species_to_family = dict(zip(mapping["Species"], mapping["Family_Updated"]))
species_to_genus  = dict(zip(mapping["Species"], mapping["Genus"]))

gt_order   = np.array([species_to_order.get(s,  "UNKNOWN") for s in species_labels])
gt_family  = np.array([species_to_family.get(s, "UNKNOWN") for s in species_labels])
gt_genus   = np.array([species_to_genus.get(s,  "UNKNOWN") for s in species_labels])
gt_species = np.array(species_labels)

gt_labels = {
    "order": gt_order, "family": gt_family,
    "genus": gt_genus, "species": gt_species,
}

print(f"  Orders: {len(set(gt_order))}  Families: {len(set(gt_family))}  "
      f"Genera: {len(set(gt_genus))}  Species: {len(set(gt_species))}", flush=True)
print(f"[STAGE 1 complete in {elapsed(t_global)}]", flush=True)


# ============================================================================
# STAGE 2+3: SKIP (hardcoded from v1)
# ============================================================================

section("STAGES 2+3: SKIPPED (RankMe + kNN from v1)")
print(f"  RankMe = {V1_RESULTS['rankme']}", flush=True)
print(f"  kNN-1 = {V1_RESULTS['knn']['knn1_species_accuracy_pct']}%", flush=True)


# ============================================================================
# STAGE 4: SPECIES K-MEANS ONLY (Order/Family/Genus from v1)
# ============================================================================

section("STAGE 4: Species K-Means (K=2540, 5 seeds) — Order/Family/Genus from v1")
t_stage = time.time()

# Start with v1 results
kmeans_results = dict(V1_RESULTS["kmeans_completed"])

# Only compute Species
K_sp = ORACLE_K["species"]
nmis, aris = [], []
for seed in SEEDS:
    t_seed = time.time()
    km = MiniBatchKMeans(
        n_clusters=K_sp, random_state=seed, batch_size=10000,
        n_init=10, max_iter=300, init="k-means++",
    )
    pred = km.fit_predict(embeddings)
    nmi_val = float(normalized_mutual_info_score(gt_species, pred))
    ari_val = float(adjusted_rand_score(gt_species, pred))
    nmis.append(nmi_val)
    aris.append(ari_val)
    print(f"  seed={seed}: NMI={nmi_val:.4f} ARI={ari_val:.4f} ({elapsed(t_seed)})", flush=True)

kmeans_results["species"] = {
    "K": K_sp, "nmi_mean": float(np.mean(nmis)), "nmi_std": float(np.std(nmis)),
    "ari_mean": float(np.mean(aris)), "ari_std": float(np.std(aris)),
    "nmi_seeds": nmis, "ari_seeds": aris,
}

print(f"\n  Species K-Means NMI: {np.mean(nmis):.4f}+/-{np.std(nmis):.4f}", flush=True)
print(f"  (512px ref: {REF_512PX['species']}  BioCLIP-2 ref: {REF_BIOCLIP2['species']})", flush=True)

print(f"\n{'Level':10s} {'224px KM-NMI':>14s} {'512px ref':>10s} {'DELTA':>8s}")
print("-" * 46)
for level in ["order", "family", "genus", "species"]:
    nmi224 = kmeans_results[level]["nmi_mean"]
    nmi512 = REF_512PX[level]
    print(f"{level:10s} {nmi224:14.4f} {nmi512:10.4f} {nmi224-nmi512:+8.4f}")

print(f"\n[STAGE 4 complete in {elapsed(t_stage)}]", flush=True)


# ============================================================================
# STAGE 5: OC-UPGMA (K_micro=5000, 5 seeds)
# ============================================================================

section(f"STAGE 5: OC-UPGMA (K_micro={K_MICRO}, 5 seeds, NMI/ARI)")
t_stage = time.time()

oc_upgma_level_data = {}

for seed in SEEDS:
    t_seed = time.time()
    print(f"\n  --- seed={seed} ---", flush=True)

    km = MiniBatchKMeans(
        n_clusters=K_MICRO, random_state=seed, batch_size=10000,
        n_init=3, max_iter=300, init="k-means++",
    )
    micro_labels = km.fit_predict(embeddings)
    centroids    = km.cluster_centers_
    print(f"    Overclustering done ({elapsed(t_seed)})", flush=True)

    t_link = time.time()
    dists = pdist(centroids, metric="cosine")
    Z     = linkage(dists, method="average")
    print(f"    Linkage done ({elapsed(t_link)})", flush=True)

    for level, K in ORACLE_K.items():
        if K > K_MICRO:
            print(f"    SKIP {level}: K={K} > K_micro={K_MICRO}", flush=True)
            continue

        cut_labels   = fcluster(Z, t=K, criterion="maxclust")
        image_labels = cut_labels[micro_labels]

        gt  = gt_labels[level]
        nmi = float(normalized_mutual_info_score(gt, image_labels))
        ari = float(adjusted_rand_score(gt, image_labels))

        if level not in oc_upgma_level_data:
            oc_upgma_level_data[level] = {"nmis": [], "aris": [], "K": K}
        oc_upgma_level_data[level]["nmis"].append(nmi)
        oc_upgma_level_data[level]["aris"].append(ari)

        print(f"    {level:8s} K={K:5d}  NMI={nmi:.4f}  ARI={ari:.4f}", flush=True)

    print(f"  seed={seed} total: {elapsed(t_seed)}", flush=True)

oc_upgma_summary = {}
for level, vals in oc_upgma_level_data.items():
    oc_upgma_summary[level] = {
        "K": vals["K"],
        "nmi_mean": float(np.mean(vals["nmis"])),
        "nmi_std":  float(np.std(vals["nmis"])),
        "ari_mean": float(np.mean(vals["aris"])),
        "ari_std":  float(np.std(vals["aris"])),
        "nmi_seeds": vals["nmis"],
        "ari_seeds": vals["aris"],
    }

print(f"\n[STAGE 5 complete in {elapsed(t_stage)}]", flush=True)


# ============================================================================
# STAGE 6: MSDA v10 via lean staircase (5 seeds)
# ============================================================================

section("STAGE 6: MSDA v10 Data-Driven Level Discovery (lean staircase, 5 seeds)")
t_stage = time.time()

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

staircase_files = []
for seed in SEEDS:
    npz_out = STAIRCASE_DIR / f"staircase_seed{seed}.npz"
    if npz_out.exists():
        print(f"  seed={seed}: staircase already exists, skipping.", flush=True)
    else:
        print(f"  seed={seed}: generating lean staircase...", flush=True)
        t_sub = time.time()
        result = subprocess.run(
            [VENV_PYTHON, LEAN_SCRIPT,
             "--embeddings", EMBEDDINGS_PATH,
             "--output-dir", str(STAIRCASE_DIR),
             "--seed", str(seed),
             "--n-candidates", "300"],
            stdout=sys.stdout, stderr=sys.stderr,
        )
        if result.returncode != 0:
            print(f"  WARNING: Lean staircase FAILED for seed={seed} (exit {result.returncode})",
                  flush=True)
            continue
        print(f"  seed={seed}: done in {elapsed(t_sub)}", flush=True)
    if npz_out.exists():
        staircase_files.append(npz_out)

print(f"\n  {len(staircase_files)}/{len(SEEDS)} staircases available", flush=True)

msda_result = None
if staircase_files:
    try:
        from msda_v10_data_driven import run_v10_pipeline, run_v9_pipeline
        print("  Imported MSDA v10 functions.", flush=True)

        results_v10, results_v9 = [], []
        for npz_path in sorted(staircase_files):
            seed = int(npz_path.stem.replace("staircase_seed", ""))
            data = np.load(str(npz_path))
            K, nmi, inp = data["K"], data["nmi"], data["inp"]

            res_v10 = run_v10_pipeline(K, nmi, inp, seed)
            res_v9  = run_v9_pipeline(K, nmi, inp, seed)
            results_v10.append(res_v10)
            results_v9.append(res_v9)

            err = res_v10.get("errors", {})
            print(f"    seed={seed:4d}: v10 "
                  f"O={res_v10.get('discovered',{}).get('order','?')} ({err.get('order','?')}%)  "
                  f"F={res_v10.get('discovered',{}).get('family','?')} ({err.get('family','?')}%)  "
                  f"G={res_v10.get('discovered',{}).get('genus','?')} ({err.get('genus','?')}%)  "
                  f"-> {res_v10.get('go')}", flush=True)

        go_v10 = sum(1 for r in results_v10 if r.get("go") == "GO")
        go_v9  = sum(1 for r in results_v9  if r.get("go") == "GO")
        print(f"\n  MSDA v10 GO rate: {go_v10}/{len(results_v10)}", flush=True)
        print(f"  MSDA v9  GO rate: {go_v9}/{len(results_v9)}", flush=True)

        msda_result = {
            "n_staircases": len(staircase_files),
            "v10_go_rate": f"{go_v10}/{len(results_v10)}",
            "v9_go_rate":  f"{go_v9}/{len(results_v9)}",
            "v10_results": results_v10,
            "v9_results":  results_v9,
        }
    except Exception as e:
        print(f"  ERROR: {e}", flush=True)
        msda_result = {"error": str(e)}
else:
    msda_result = {"error": "no_staircase_files_generated"}

print(f"\n[STAGE 6 complete in {elapsed(t_stage)}]", flush=True)


# ============================================================================
# STAGE 7: MONOTONICITY BOOTSTRAP + PERMUTATION TEST
# ============================================================================

section("STAGE 7: Taxonomic Monotonicity (10K bootstrap + 10K permutation)")
t_stage = time.time()

known_species = set(mapping["Species"].tolist())
taxonomy_lookup = {
    row["Species"]: {
        "genus": row["Genus"], "family": row["Family_Updated"],
        "order": row["Order_BetancurR2017"],
    }
    for _, row in mapping.iterrows()
}

print("Computing species centroids...", flush=True)
t_centroids = time.time()

species_indices = defaultdict(list)
for i, sp in enumerate(species_labels):
    if sp in known_species:
        species_indices[sp].append(i)

species_names_mono = sorted(species_indices.keys())
n_sp_mono = len(species_names_mono)
centroids_mono = np.zeros((n_sp_mono, embeddings.shape[1]), dtype=np.float32)

for idx, sp in enumerate(species_names_mono):
    c = embeddings[species_indices[sp]].mean(axis=0)
    norm = np.linalg.norm(c)
    centroids_mono[idx] = c / norm if norm > 0 else c

print(f"  {n_sp_mono} species, {elapsed(t_centroids)}", flush=True)

# Free image-level embeddings
del embeddings
gc.collect()
print("  Image-level embeddings freed.", flush=True)

# Per-species taxonomy IDs
genus_map, family_map, order_map = {}, {}, {}
genus_ids  = np.zeros(n_sp_mono, dtype=np.int32)
family_ids = np.zeros(n_sp_mono, dtype=np.int32)
order_ids  = np.zeros(n_sp_mono, dtype=np.int32)

for i, sp in enumerate(species_names_mono):
    tax = taxonomy_lookup[sp]
    g, fam, o = tax["genus"], tax["family"], tax["order"]
    if g   not in genus_map:   genus_map[g]     = len(genus_map)
    if fam not in family_map:  family_map[fam]  = len(family_map)
    if o   not in order_map:   order_map[o]     = len(order_map)
    genus_ids[i]  = genus_map[g]
    family_ids[i] = family_map[fam]
    order_ids[i]  = order_map[o]

# Pairwise cosine similarity
print("Computing pairwise cosine similarity...", flush=True)
t_sim = time.time()
sim = centroids_mono @ centroids_mono.T
np.clip(sim, -1.0, 1.0, out=sim)
print(f"  Sim matrix: {sim.shape}  ({elapsed(t_sim)})", flush=True)

triu_i, triu_j = np.triu_indices(n_sp_mono, k=1)
all_distances   = 1.0 - sim[triu_i, triu_j]
del sim; gc.collect()
print(f"  {len(all_distances):,} pairs", flush=True)

# Classify pairs
same_genus  = genus_ids[triu_i]  == genus_ids[triu_j]
same_family = family_ids[triu_i] == family_ids[triu_j]
same_order  = order_ids[triu_i]  == order_ids[triu_j]

group_labels_arr = np.full(len(triu_i), 3, dtype=np.int8)
group_labels_arr[same_order  & ~same_family] = 2
group_labels_arr[same_family & ~same_genus]  = 1
group_labels_arr[same_genus]                 = 0

GROUP_NAMES = ["same_genus", "same_family", "same_order", "diff_order"]
group_dists = {g: all_distances[group_labels_arr == g] for g in range(4)}
for g in range(4):
    print(f"  Group {g} ({GROUP_NAMES[g]}): {len(group_dists[g]):,} pairs", flush=True)

obs_means    = [float(np.mean(group_dists[g])) for g in range(4)]
obs_monotonic = all(obs_means[i] < obs_means[i+1] for i in range(3))
print(f"\n  Observed means: {[f'{m:.4f}' for m in obs_means]}", flush=True)
print(f"  Monotonic: {obs_monotonic}", flush=True)

boundary_names = ["genus_to_family", "family_to_order", "order_to_different"]
obs_cohens_d_vals = {}
for b, name in enumerate(boundary_names):
    obs_cohens_d_vals[name] = cohens_d(group_dists[b], group_dists[b+1])
    print(f"  Cohen's d ({name}): {obs_cohens_d_vals[name]:.4f}", flush=True)

# Bootstrap (10K)
print(f"\n  Bootstrap ({N_BOOTSTRAP:,} resamples)...", flush=True)
rng = np.random.default_rng(42)
t_boot = time.time()
boot_means  = np.zeros((N_BOOTSTRAP, 4))
n_mono_boot = 0

for b in range(N_BOOTSTRAP):
    if (b + 1) % 2000 == 0:
        el  = time.time() - t_boot
        eta = el / (b+1) * (N_BOOTSTRAP - b - 1)
        print(f"    Bootstrap {b+1}/{N_BOOTSTRAP} ({el:.0f}s, ETA {eta:.0f}s)", flush=True)
    for g in range(4):
        n_g = len(group_dists[g])
        idx = rng.integers(0, n_g, size=n_g)
        boot_means[b, g] = np.mean(group_dists[g][idx])
    if all(boot_means[b, i] < boot_means[b, i+1] for i in range(3)):
        n_mono_boot += 1

boot_time = time.time() - t_boot
mono_boot_pct = n_mono_boot / N_BOOTSTRAP * 100
print(f"  Bootstrap done in {boot_time:.0f}s", flush=True)
print(f"  Monotonicity: {n_mono_boot}/{N_BOOTSTRAP} ({mono_boot_pct:.2f}%)", flush=True)

boot_ci_means = {}
for g in range(4):
    arr = boot_means[:, g]
    boot_ci_means[GROUP_NAMES[g]] = {
        "observed":  obs_means[g],
        "ci_lower":  float(np.percentile(arr, 2.5)),
        "ci_upper":  float(np.percentile(arr, 97.5)),
        "boot_mean": float(np.mean(arr)),
        "boot_std":  float(np.std(arr)),
    }

cis_non_overlap = all(
    boot_ci_means[GROUP_NAMES[g]]["ci_upper"] < boot_ci_means[GROUP_NAMES[g+1]]["ci_lower"]
    for g in range(3)
)
print(f"  CIs non-overlapping: {cis_non_overlap}", flush=True)

# Permutation test (10K)
print(f"\n  Permutation test ({N_PERMUTATIONS:,} permutations)...", flush=True)
t_perm     = time.time()
n_mono_perm = 0
perm_diffs  = np.zeros(N_PERMUTATIONS)
n_pairs_total = len(all_distances)

for p in range(N_PERMUTATIONS):
    if (p + 1) % 1000 == 0:
        el  = time.time() - t_perm
        eta = el / (p+1) * (N_PERMUTATIONS - p - 1)
        print(f"    Perm {p+1}/{N_PERMUTATIONS} ({el:.0f}s, ETA {eta:.0f}s)", flush=True)

    perm_genus  = rng.permutation(genus_ids)
    perm_family = rng.permutation(family_ids)
    perm_order  = rng.permutation(order_ids)

    p_same_genus  = perm_genus[triu_i]  == perm_genus[triu_j]
    p_same_family = perm_family[triu_i] == perm_family[triu_j]
    p_same_order  = perm_order[triu_i]  == perm_order[triu_j]

    p_labels = np.full(n_pairs_total, 3, dtype=np.int8)
    p_labels[p_same_order  & ~p_same_family] = 2
    p_labels[p_same_family & ~p_same_genus]  = 1
    p_labels[p_same_genus]                   = 0

    p_means = np.array([
        np.mean(all_distances[p_labels == g]) if np.any(p_labels == g) else 0.0
        for g in range(4)
    ])

    if all(p_means[i] < p_means[i+1] for i in range(3)):
        n_mono_perm += 1
    perm_diffs[p] = p_means[3] - p_means[0]

perm_time  = time.time() - t_perm
obs_diff   = obs_means[3] - obs_means[0]
p_mono     = (n_mono_perm + 1) / (N_PERMUTATIONS + 1)
p_diff_val = (np.sum(perm_diffs >= obs_diff) + 1) / (N_PERMUTATIONS + 1)
z_score    = (
    (obs_diff - float(np.mean(perm_diffs))) / float(np.std(perm_diffs))
    if float(np.std(perm_diffs)) > 0 else float("inf")
)

print(f"\n  Permutation done in {perm_time:.0f}s", flush=True)
print(f"  Observed diff (diff_order - same_genus): {obs_diff:.4f}", flush=True)
print(f"  p-value (monotonicity): {p_mono:.6f}", flush=True)
print(f"  p-value (mean diff):    {p_diff_val:.6f}", flush=True)
print(f"  Z-score:                {z_score:.2f}", flush=True)
print(f"  (512px DINOv3-7B ref: p_diff=0.0001, Z=165.19)", flush=True)

monotonicity_result = {
    "n_species": n_sp_mono,
    "n_pairs":   int(n_pairs_total),
    "observed": {
        "means":     {GROUP_NAMES[g]: obs_means[g] for g in range(4)},
        "monotonic": bool(obs_monotonic),
        "cohens_d":  obs_cohens_d_vals,
    },
    "bootstrap": {
        "n_resamples":         N_BOOTSTRAP,
        "n_monotonic":         n_mono_boot,
        "monotonicity_pct":    mono_boot_pct,
        "cis_non_overlapping": cis_non_overlap,
        "ci_means":            boot_ci_means,
        "time_s":              boot_time,
    },
    "permutation_test": {
        "n_permutations":  N_PERMUTATIONS,
        "n_monotonic":     n_mono_perm,
        "p_monotonicity":  float(p_mono),
        "p_mean_diff":     float(p_diff_val),
        "obs_diff":        float(obs_diff),
        "perm_diff_mean":  float(np.mean(perm_diffs)),
        "perm_diff_std":   float(np.std(perm_diffs)),
        "z_score":         float(z_score),
        "time_s":          perm_time,
    },
}

print(f"\n[STAGE 7 complete in {elapsed(t_stage)}]", flush=True)


# ============================================================================
# STAGE 8: SAVE COMBINED RESULTS
# ============================================================================

section("STAGE 8: Save Combined Results")

total_time_s = time.time() - t_global

output = {
    "experiment": "224px Resolution Control v2: DINOv3-7B CLS at 224px (resumed from v1)",
    "date": __import__("datetime").datetime.now().isoformat(),
    "metadata": {
        "embedding_path":   EMBEDDINGS_PATH,
        "n_images":         391374,
        "embedding_dim":    4096,
        "input_resolution": "224px",
        "seeds":            SEEDS,
        "oracle_k":         ORACLE_K,
        "k_micro":          K_MICRO,
        "v2_total_time_s":  total_time_s,
        "v2_total_time_min": total_time_s / 60,
        "note": "v2 resumes from v1. Stages 2-3 and K-Means O/F/G are from v1 (job <JOB>).",
    },
    "comparison_baselines": {
        "dinov3_7b_512px_kmeans_nmi": REF_512PX,
        "bioclip2_224px_kmeans_nmi":  REF_BIOCLIP2,
    },
    "rankme":       {"rankme": V1_RESULTS["rankme"]},
    "knn":          V1_RESULTS["knn"],
    "kmeans":       kmeans_results,
    "oc_upgma":     oc_upgma_summary,
    "msda_v10":     msda_result,
    "monotonicity": monotonicity_result,
}

with open(str(OUTPUT_JSON), "w") as f:
    json.dump(output, f, indent=2, default=str)

print(f"\nResults saved to: {OUTPUT_JSON}", flush=True)
print(f"v2 runtime: {total_time_s/60:.1f} min", flush=True)


# ============================================================================
# FINAL SUMMARY
# ============================================================================

section("FINAL SUMMARY")

print(f"\nRankMe: {V1_RESULTS['rankme']}  (512px ref: 2573)", flush=True)
print(f"kNN-1 species accuracy: {V1_RESULTS['knn']['knn1_species_accuracy_pct']}%  "
      f"(512px ref: 87.08%)", flush=True)

print(f"\n{'Level':10s} {'KM-NMI 224px':>14s} {'KM-NMI 512px':>14s} "
      f"{'DELTA':>8s} {'OC-NMI 224px':>14s}")
print("-" * 65)
for level in ["order", "family", "genus", "species"]:
    km224 = kmeans_results[level]["nmi_mean"]
    km512 = REF_512PX[level]
    oc224 = oc_upgma_summary.get(level, {}).get("nmi_mean", float("nan"))
    print(f"{level:10s} {km224:14.4f} {km512:14.4f} {km224-km512:+8.4f} {oc224:14.4f}")

if isinstance(msda_result, dict) and "v10_go_rate" in msda_result:
    print(f"\nMSDA v10 GO rate: {msda_result['v10_go_rate']}", flush=True)

mono = monotonicity_result
print(f"\nMonotonicity: {mono['observed']['monotonic']}  "
      f"(bootstrap: {mono['bootstrap']['monotonicity_pct']:.1f}%)", flush=True)
print(f"p-value (mean diff): {mono['permutation_test']['p_mean_diff']:.6f}  "
      f"Z={mono['permutation_test']['z_score']:.2f}", flush=True)

print(f"\nOutput JSON: {OUTPUT_JSON}", flush=True)
print("Done.", flush=True)
