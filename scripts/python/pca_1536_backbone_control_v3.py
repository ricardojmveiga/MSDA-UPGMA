#!/usr/bin/env python3
"""
PCA-1536 Dimensionality Control: DINOv3-7B (4096->1536) vs DINOv2-g/14 (1536)
===============================================================================

Question: is the DINOv3-7B advantage due to model capacity or
higher dimensionality? By projecting DINOv3-7B to match DINOv2-g/14's 1536 dims,
we isolate capacity from dimensionality.

FIX over v2 (all UNKNOWN species):
  The CSV columns are capitalized and differently named than assumed in v1.
  Actual columns: Species, Genus, Family_Updated, Order_BetancurR2017, Order_ECoF2026
  v2 used p.split("/")[0] for species extraction - paths are ABSOLUTE so parts[0]="" → all UNKNOWN.

Method:
  Stage 1: Load DINOv3-7B 4096-dim and DINOv2-g/14 1536-dim embeddings.
  Stage 2: PCA project DINOv3-7B from 4096 -> 1536 (StandardScaler first). L2-normalize.
  Stage 3: Save PCA-projected embeddings to pca_1536_results/ for lean staircase.
  Stage 4: Generate lean staircases (5 seeds) for BOTH backbones via subprocess calls
           to generate_staircase_lean.py (NOT reimplemented here).
  Stage 5: Run MSDA v10 on the PCA-1536 staircases via subprocess call to
           msda_v10_data_driven.py (reads from its hardcoded paths -- we pass a
           custom NPZ directory via a thin wrapper call).
  Stage 6: Oracle K-Means comparison (NMI/ARI at matched 1536 dims, 5 seeds).
  Stage 7: OC-UPGMA comparison (K_micro=5000, 5 seeds).
  Stage 8: Save combined results JSON.

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import json
import os
import sys
import subprocess
import time
import warnings

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

warnings.filterwarnings("ignore")

# ============================================================================
# PATHS
# ============================================================================

BASE = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
SCRIPTS_DIR = f"{BASE}/scripts"

DINOV3_PATH = f"{BASE}/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"
DINOV2G_PATH = f"{BASE}/dinov2_giant_reg_518px/cls_embeddings.npy"
PATHS_JSON   = f"{BASE}/dinov3_7b_ssl_v2.3_512px/paths.json"
MAPPING_CSV  = f"{BASE}/metadata/species_order_mapping_dual_taxonomy.csv"

VENV_PYTHON  = "<CRESCO8_ROOT>/PFS/ltmp/venv_pytorch29_xpu/bin/python3"
LEAN_SCRIPT  = f"{SCRIPTS_DIR}/generate_staircase_lean.py"
MSDA_SCRIPT  = f"{SCRIPTS_DIR}/msda_v10_data_driven.py"

TARGET_DIM   = 1536
K_MICRO      = 5000
SEEDS        = [42, 123, 456, 789, 2024]
ORACLE_K     = {"order": 68, "family": 252, "genus": 982, "species": 2540}

OUTPUT_DIR      = Path(f"{BASE}/pca_1536_results")
PCA_EMB_PATH    = OUTPUT_DIR / "dinov3_7b_pca1536_embeddings.npy"
PCA_STAIR_DIR   = OUTPUT_DIR / "pca1536_staircases"
DINOV2G_STAIR_DIR = OUTPUT_DIR / "dinov2g_staircases"
OUTPUT_JSON     = OUTPUT_DIR / "pca_1536_backbone_control_v3.json"

OUTPUT_DIR.mkdir(exist_ok=True)
PCA_STAIR_DIR.mkdir(exist_ok=True)
DINOV2G_STAIR_DIR.mkdir(exist_ok=True)

# ============================================================================
# HELPERS
# ============================================================================

def section(title):
    bar = "=" * 60
    print(f"\n{bar}\n{title}\n{bar}", flush=True)


def run_subprocess(cmd, label):
    """Run a subprocess and stream output. Raise on non-zero exit."""
    print(f"\n[SUBPROCESS] {label}", flush=True)
    print(f"  cmd: {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.time()
    result = subprocess.run(
        [str(c) for c in cmd],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed with code {result.returncode}: {label}"
        )
    print(f"  [DONE in {elapsed:.1f}s]", flush=True)
    return result


# ============================================================================
# STAGE 1: LOAD DATA
# ============================================================================

section("STAGE 1: Load Embeddings + Taxonomy")
t_global = time.time()

print("Loading DINOv3-7B embeddings...", flush=True)
dinov3 = np.load(DINOV3_PATH)
print(f"  DINOv3-7B: {dinov3.shape}  ({dinov3.nbytes/1e9:.2f} GB)", flush=True)

print("Loading DINOv2-g/14 embeddings...", flush=True)
dinov2g = np.load(DINOV2G_PATH)
print(f"  DINOv2-g/14: {dinov2g.shape}  ({dinov2g.nbytes/1e9:.2f} GB)", flush=True)

# Load image paths to extract species labels
print("Loading paths.json...", flush=True)
with open(PATHS_JSON) as f:
    paths = json.load(f)

species_labels = []
for p in paths:
    #parts = p.split("/")  # REMOVED: paths are absolute, this gives empty string
    species_labels.append(os.path.basename(os.path.dirname(p)))

print(f"  {len(species_labels)} image paths loaded", flush=True)

# ============================================================================
# LOAD TAXONOMY  -- FIX: use actual CSV column names
# ============================================================================
# Actual CSV columns (verified from header):
#   Species, Genus, Family_Original, Family_Updated,
#   Order_Original, Order_ECoF2026, Order_BetancurR2017
# v1 incorrectly used: species, genus, family, order_betancur

print("Loading taxonomy from CSV...", flush=True)
mapping = pd.read_csv(MAPPING_CSV)
print(f"  CSV columns: {list(mapping.columns)}", flush=True)
print(f"  CSV rows: {len(mapping)}", flush=True)

# Build lookup dicts from the correct column names
species_to_order  = dict(zip(mapping["Species"], mapping["Order_BetancurR2017"]))
species_to_family = dict(zip(mapping["Species"], mapping["Family_Updated"]))
species_to_genus  = dict(zip(mapping["Species"], mapping["Genus"]))

gt_order   = np.array([species_to_order.get(s, "UNKNOWN")  for s in species_labels])
gt_family  = np.array([species_to_family.get(s, "UNKNOWN") for s in species_labels])
gt_genus   = np.array([species_to_genus.get(s, "UNKNOWN")  for s in species_labels])
gt_species = np.array(species_labels)

n_unknown_order  = np.sum(gt_order  == "UNKNOWN")
n_unknown_family = np.sum(gt_family == "UNKNOWN")
n_unknown_genus  = np.sum(gt_genus  == "UNKNOWN")

print(f"  Orders : {len(set(gt_order))}  (UNKNOWN={n_unknown_order})", flush=True)
print(f"  Families: {len(set(gt_family))} (UNKNOWN={n_unknown_family})", flush=True)
print(f"  Genera : {len(set(gt_genus))} (UNKNOWN={n_unknown_genus})", flush=True)
print(f"  Species: {len(set(gt_species))}", flush=True)

if n_unknown_order > 0 or n_unknown_family > 0 or n_unknown_genus > 0:
    print("  WARNING: Some images have no taxonomy match -- "
          "check species name alignment between paths.json and CSV.", flush=True)

gt_labels = {
    "order":   gt_order,
    "family":  gt_family,
    "genus":   gt_genus,
    "species": gt_species,
}

# ============================================================================
# STAGE 2: PCA PROJECTION  4096 -> 1536
# ============================================================================

section(f"STAGE 2: PCA DINOv3-7B 4096 -> {TARGET_DIM}")
t_pca = time.time()

print("Fitting StandardScaler...", flush=True)
scaler = StandardScaler()
dinov3_scaled = scaler.fit_transform(dinov3)
print(f"  Scaled shape: {dinov3_scaled.shape}", flush=True)

print(f"Fitting PCA(n_components={TARGET_DIM})...", flush=True)
pca = PCA(n_components=TARGET_DIM, random_state=42)
dinov3_pca = pca.fit_transform(dinov3_scaled)

var_retained = float(pca.explained_variance_ratio_.sum())
print(f"  Variance retained: {var_retained*100:.2f}%", flush=True)
print(f"  Top-10 component variances: "
      f"{[round(float(v)*100, 2) for v in pca.explained_variance_ratio_[:10]]}", flush=True)
print(f"  PCA time: {time.time()-t_pca:.1f}s", flush=True)

# L2-normalize (same as extraction pipeline post-processing)
print("L2-normalizing PCA embeddings...", flush=True)
norms = np.linalg.norm(dinov3_pca, axis=1, keepdims=True)
dinov3_pca = dinov3_pca / np.clip(norms, 1e-8, None)
print(f"  Post-norm stats: mean_norm={np.linalg.norm(dinov3_pca, axis=1).mean():.4f}",
      flush=True)

# Also L2-normalize DINOv2-g (should already be, but ensure consistency)
print("L2-normalizing DINOv2-g embeddings...", flush=True)
norms_g = np.linalg.norm(dinov2g, axis=1, keepdims=True)
dinov2g_norm = dinov2g / np.clip(norms_g, 1e-8, None)

# ============================================================================
# STAGE 3: SAVE PCA-PROJECTED EMBEDDINGS
# ============================================================================

section("STAGE 3: Save PCA-1536 Embeddings")

if PCA_EMB_PATH.exists():
    print(f"  PCA embeddings already exist at {PCA_EMB_PATH} -- skipping save.", flush=True)
else:
    print(f"  Saving to {PCA_EMB_PATH} ...", flush=True)
    np.save(str(PCA_EMB_PATH), dinov3_pca.astype(np.float32))
    print(f"  Saved: {PCA_EMB_PATH}  ({PCA_EMB_PATH.stat().st_size/1e9:.2f} GB)", flush=True)

# Also save DINOv2-g normalized copy for the lean staircase (needs its own path)
DINOV2G_NORM_PATH = OUTPUT_DIR / "dinov2g_1536_l2norm_embeddings.npy"
if DINOV2G_NORM_PATH.exists():
    print(f"  DINOv2-g normalized already at {DINOV2G_NORM_PATH} -- skipping.", flush=True)
else:
    print(f"  Saving DINOv2-g L2-norm to {DINOV2G_NORM_PATH} ...", flush=True)
    np.save(str(DINOV2G_NORM_PATH), dinov2g_norm.astype(np.float32))
    print(f"  Saved.", flush=True)

print(f"\nStage 1-3 total: {(time.time()-t_global)/60:.1f} min", flush=True)

# ============================================================================
# STAGE 4: GENERATE LEAN STAIRCASES  (subprocess calls)
# ============================================================================

section("STAGE 4: Lean Staircases via generate_staircase_lean.py")

# Note: generate_staircase_lean.py uses RankMe internally to determine K_species.
# For PCA-1536 embeddings the RankMe value will differ from the full 4096-dim,
# but that is intentional: we want the backbone-appropriate K_species anchor.

def generate_staircases(emb_path, output_dir, label):
    """Run generate_staircase_lean.py for 5 seeds. Skip seeds already done."""
    print(f"\n  Generating staircases for {label}", flush=True)
    for seed in SEEDS:
        npz_out = output_dir / f"staircase_seed{seed}.npz"
        if npz_out.exists():
            print(f"    seed={seed}: already exists, skipping.", flush=True)
            continue
        run_subprocess(
            [VENV_PYTHON, LEAN_SCRIPT,
             "--embeddings", str(emb_path),
             "--output-dir", str(output_dir),
             "--seed", str(seed),
             "--n-candidates", "300"],
            label=f"{label} seed={seed}",
        )

generate_staircases(PCA_EMB_PATH,      PCA_STAIR_DIR,    "DINOv3-7B PCA-1536")
generate_staircases(DINOV2G_NORM_PATH, DINOV2G_STAIR_DIR, "DINOv2-g/14 1536")

print(f"\nStage 4 complete. Staircase files:", flush=True)
for f in sorted(PCA_STAIR_DIR.glob("staircase_seed*.npz")):
    print(f"  [PCA1536]  {f}", flush=True)
for f in sorted(DINOV2G_STAIR_DIR.glob("staircase_seed*.npz")):
    print(f"  [DINOv2-g] {f}", flush=True)

# ============================================================================
# STAGE 5: MSDA v10  (inline -- avoids hardcoded path coupling in msda_v10)
# ============================================================================
# msda_v10_data_driven.py reads from hardcoded NPZ paths (original seeds 42/123/456/789/2024
# from hadak_v10_0_1_results/ and new seeds 100-119 from multiseed/).
# Rather than patching that script, we run MSDA inline using its public functions,
# which we import directly.  This is cleaner and avoids subprocess path coupling.

section("STAGE 5: MSDA v10 on PCA-1536 and DINOv2-g Staircases")

# Add scripts dir to path for direct import
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

try:
    from msda_v10_data_driven import (
        run_v10_pipeline,
        run_v9_pipeline,
        bootstrap_ci,
        ORACLE,
    )
    print("  Imported MSDA v10 functions successfully.", flush=True)
except ImportError as e:
    print(f"  ERROR importing MSDA v10: {e}", flush=True)
    print("  Skipping MSDA stage -- K-Means and OC-UPGMA results will still be saved.", flush=True)
    run_v10_pipeline = None

def run_msda_on_dir(staircase_dir, label):
    """Run v9 and v10 pipelines on all NPZ files in staircase_dir."""
    if run_v10_pipeline is None:
        return None

    npz_files = sorted(staircase_dir.glob("staircase_seed*.npz"))
    if not npz_files:
        print(f"  No NPZ files found in {staircase_dir}", flush=True)
        return None

    print(f"\n  Running MSDA v10 on {len(npz_files)} staircases for {label}", flush=True)
    results_v9  = []
    results_v10 = []

    for npz_path in npz_files:
        seed = int(npz_path.stem.replace("staircase_seed", ""))
        data = np.load(str(npz_path))
        K    = data["K"]
        nmi  = data["nmi"]
        inp  = data["inp"]

        res_v9  = run_v9_pipeline(K, nmi, inp, seed)
        res_v10 = run_v10_pipeline(K, nmi, inp, seed)

        results_v9.append(res_v9)
        results_v10.append(res_v10)

        err_v10 = res_v10.get("errors", {})
        print(
            f"    seed={seed:4d}: v10 "
            f"O={res_v10.get('discovered',{}).get('order','?')} ({err_v10.get('order','?')}%)  "
            f"F={res_v10.get('discovered',{}).get('family','?')} ({err_v10.get('family','?')}%)  "
            f"G={res_v10.get('discovered',{}).get('genus','?')} ({err_v10.get('genus','?')}%)  "
            f"-> {res_v10.get('go')}",
            flush=True,
        )

    go_v10 = sum(1 for r in results_v10 if r.get("go") == "GO")
    go_v9  = sum(1 for r in results_v9  if r.get("go") == "GO")
    print(f"\n  {label} v10 GO: {go_v10}/{len(results_v10)}", flush=True)
    print(f"  {label} v9  GO: {go_v9}/{len(results_v9)}", flush=True)

    # Per-level error summary
    for level in ["order", "family", "genus"]:
        errs = [r["errors"][level] for r in results_v10
                if "error" not in r and r["errors"].get(level) is not None]
        if errs:
            med, ci_lo, ci_hi = bootstrap_ci(errs)
            ci_str = f"[{ci_lo:.1f}, {ci_hi:.1f}]" if ci_lo is not None else "[N/A]"
            print(f"  {label} {level:8s}: median={med:.1f}% {ci_str}", flush=True)

    return {
        "label": label,
        "n_staircases": len(npz_files),
        "v9_go_rate":  f"{go_v9}/{len(results_v9)}",
        "v10_go_rate": f"{go_v10}/{len(results_v10)}",
        "v9_results":  results_v9,
        "v10_results": results_v10,
    }

msda_pca1536  = run_msda_on_dir(PCA_STAIR_DIR,    "DINOv3-7B PCA-1536")
msda_dinov2g  = run_msda_on_dir(DINOV2G_STAIR_DIR, "DINOv2-g/14 1536")

# ============================================================================
# STAGE 6: ORACLE K-MEANS COMPARISON  (NMI/ARI at matched 1536 dims)
# ============================================================================

section("STAGE 6: Oracle K-Means (5 seeds, NMI/ARI)")

results_km = {
    "dinov3_pca1536": {},
    "dinov2g_1536":   {},
    "metadata": {
        "target_dim":            TARGET_DIM,
        "pca_variance_retained": var_retained,
        "seeds":                 SEEDS,
        "oracle_k":              ORACLE_K,
    },
}

for backbone_name, emb in [("dinov3_pca1536", dinov3_pca),
                            ("dinov2g_1536",   dinov2g_norm)]:
    print(f"\n  === {backbone_name} ===", flush=True)
    results_km[backbone_name] = {}

    for level, K in ORACLE_K.items():
        gt   = gt_labels[level]
        nmis = []
        aris = []

        for seed in SEEDS:
            km = MiniBatchKMeans(
                n_clusters=K,
                random_state=seed,
                batch_size=4096,
                n_init=10,
                max_iter=300,
                init="k-means++",
            )
            pred = km.fit_predict(emb)
            nmis.append(float(normalized_mutual_info_score(gt, pred)))
            aris.append(float(adjusted_rand_score(gt, pred)))

        mean_nmi = float(np.mean(nmis))
        std_nmi  = float(np.std(nmis))
        mean_ari = float(np.mean(aris))
        std_ari  = float(np.std(aris))

        results_km[backbone_name][level] = {
            "nmi_mean":  mean_nmi, "nmi_std":  std_nmi,
            "ari_mean":  mean_ari, "ari_std":  std_ari,
            "nmi_seeds": nmis,     "ari_seeds": aris,
        }

        print(
            f"    {level:8s} K={K:5d}  "
            f"NMI={mean_nmi:.4f}+/-{std_nmi:.4f}  "
            f"ARI={mean_ari:.4f}+/-{std_ari:.4f}",
            flush=True,
        )

# Print comparison table
print(f"\n{'='*60}", flush=True)
print("K-Means NMI comparison: DINOv3-7B PCA-1536 vs DINOv2-g/14 1536")
print(f"{'Level':10s} {'DINOv3-PCA':>12s} {'DINOv2-g':>12s} {'ΔNMI':>10s} {'Winner':>10s}")
print("-" * 58)
for level in ["order", "family", "genus", "species"]:
    nmi3  = results_km["dinov3_pca1536"][level]["nmi_mean"]
    nmi2  = results_km["dinov2g_1536"][level]["nmi_mean"]
    delta = nmi3 - nmi2
    winner = "DINOv3" if delta > 0 else "DINOv2-g"
    print(f"{level:10s} {nmi3:12.4f} {nmi2:12.4f} {delta:+10.4f} {winner:>10s}")

# ============================================================================
# STAGE 7: OC-UPGMA COMPARISON
# ============================================================================

section(f"STAGE 7: OC-UPGMA (K_micro={K_MICRO}, 5 seeds)")

results_oc = {}

for backbone_name, emb in [("dinov3_pca1536", dinov3_pca),
                            ("dinov2g_1536",   dinov2g_norm)]:
    print(f"\n  === {backbone_name} OC-UPGMA ===", flush=True)
    oc_results = {}

    for seed in SEEDS:
        t_seed = time.time()

        # Step 1: Overclustering
        km = MiniBatchKMeans(
            n_clusters=K_MICRO,
            random_state=seed,
            batch_size=4096,
            n_init=3,
            max_iter=300,
            init="k-means++",
        )
        micro_labels = km.fit_predict(emb)
        centroids    = km.cluster_centers_

        # Step 2: UPGMA linkage on centroids (average = UPGMA)
        dists = pdist(centroids, metric="cosine")
        Z     = linkage(dists, method="average")

        # Step 3: Cut at each oracle K
        for level, K in ORACLE_K.items():
            if K > K_MICRO:
                print(f"    WARNING: K={K} > K_micro={K_MICRO} -- "
                      f"skipping {level} for seed={seed}", flush=True)
                continue
            cut_labels   = fcluster(Z, t=K, criterion="maxclust")
            image_labels = cut_labels[micro_labels]

            gt  = gt_labels[level]
            nmi = float(normalized_mutual_info_score(gt, image_labels))
            ari = float(adjusted_rand_score(gt, image_labels))

            if level not in oc_results:
                oc_results[level] = {"nmis": [], "aris": []}
            oc_results[level]["nmis"].append(nmi)
            oc_results[level]["aris"].append(ari)

        print(f"    seed={seed} done in {time.time()-t_seed:.1f}s", flush=True)

    oc_key = f"{backbone_name}_oc_upgma"
    results_oc[oc_key] = {}
    for level, vals in oc_results.items():
        mn = float(np.mean(vals["nmis"]))
        sn = float(np.std(vals["nmis"]))
        ma = float(np.mean(vals["aris"]))
        sa = float(np.std(vals["aris"]))
        results_oc[oc_key][level] = {
            "nmi_mean": mn, "nmi_std": sn,
            "ari_mean": ma, "ari_std": sa,
            "nmi_seeds": vals["nmis"],
            "ari_seeds": vals["aris"],
        }
        print(
            f"    {level:8s}  NMI={mn:.4f}+/-{sn:.4f}  ARI={ma:.4f}+/-{sa:.4f}",
            flush=True,
        )

# Print OC-UPGMA comparison
print(f"\n{'='*60}", flush=True)
print("OC-UPGMA NMI: DINOv3-7B PCA-1536 vs DINOv2-g/14 1536")
print(f"{'Level':10s} {'DINOv3-PCA':>12s} {'DINOv2-g':>12s} {'ΔNMI':>10s}")
print("-" * 48)
for level in ["order", "family", "genus", "species"]:
    d3_key = "dinov3_pca1536_oc_upgma"
    d2_key = "dinov2g_1536_oc_upgma"
    if level in results_oc.get(d3_key, {}) and level in results_oc.get(d2_key, {}):
        nmi3  = results_oc[d3_key][level]["nmi_mean"]
        nmi2  = results_oc[d2_key][level]["nmi_mean"]
        delta = nmi3 - nmi2
        print(f"{level:10s} {nmi3:12.4f} {nmi2:12.4f} {delta:+10.4f}")
    else:
        print(f"{level:10s}  (missing data)", flush=True)

# ============================================================================
# STAGE 8: SAVE COMBINED RESULTS
# ============================================================================

section("STAGE 8: Save Combined Results")

total_time_s = time.time() - t_global

output = {
    "experiment":   "PCA-1536 Dimensionality Control v3",
    "description":  (
        "DINOv3-7B 4096->1536 PCA vs DINOv2-g/14 native 1536. "
        "Dimensionality control: isolates model capacity from embedding dimensionality."
    ),
    "date":         __import__("datetime").datetime.now().isoformat(),
    "fix_over_v1":  (
        "KeyError 'species' fixed. Correct CSV columns: "
        "Species, Genus, Family_Updated, Order_BetancurR2017. "
        "v1 used lowercase names that do not exist in the CSV."
    ),
    "metadata": {
        "target_dim":            TARGET_DIM,
        "pca_variance_retained": var_retained,
        "seeds":                 SEEDS,
        "oracle_k":              ORACLE_K,
        "k_micro":               K_MICRO,
        "total_time_s":          total_time_s,
        "dinov3_path":           DINOV3_PATH,
        "dinov2g_path":          DINOV2G_PATH,
        "pca_emb_path":          str(PCA_EMB_PATH),
    },
    "pca_info": {
        "scaler": "StandardScaler",
        "n_components": TARGET_DIM,
        "variance_retained_pct": round(var_retained * 100, 2),
        "top10_component_variances_pct": [
            round(float(v) * 100, 4) for v in pca.explained_variance_ratio_[:10]
        ],
    },
    "msda_pca1536":  msda_pca1536,
    "msda_dinov2g":  msda_dinov2g,
    "kmeans_results": results_km,
    "oc_upgma_results": results_oc,
}

with open(str(OUTPUT_JSON), "w") as f:
    json.dump(output, f, indent=2, default=str)

print(f"\nResults saved to: {OUTPUT_JSON}", flush=True)

# ============================================================================
# FINAL SUMMARY
# ============================================================================

section("SUMMARY")

print(f"Total time: {total_time_s/60:.1f} min\n", flush=True)
print("PCA variance retained: {:.2f}%".format(var_retained * 100), flush=True)
print("")
print(f"{'Level':10s} {'KM-NMI DINOv3-PCA':>20s} {'KM-NMI DINOv2-g':>18s} {'ΔNMI':>10s}")
print("-" * 62)
for level in ["order", "family", "genus", "species"]:
    nmi3  = results_km["dinov3_pca1536"][level]["nmi_mean"]
    nmi2  = results_km["dinov2g_1536"][level]["nmi_mean"]
    delta = nmi3 - nmi2
    print(f"{level:10s} {nmi3:20.4f} {nmi2:18.4f} {delta:+10.4f}")

if msda_pca1536 and msda_dinov2g:
    go3 = msda_pca1536["v10_go_rate"]
    go2 = msda_dinov2g["v10_go_rate"]
    print(f"\nMSDA v10 GO rate: DINOv3-7B PCA-1536 = {go3},  DINOv2-g/14 = {go2}", flush=True)

print(f"\nOutput JSON: {OUTPUT_JSON}", flush=True)
print(f"PCA embeddings: {PCA_EMB_PATH}", flush=True)
print("Done.", flush=True)
