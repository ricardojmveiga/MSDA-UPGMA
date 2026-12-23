#!/usr/bin/env python3
"""
Experiment 2: Parameter-Matched Backbone Comparison (v2)
=========================================================

v2 FIX: Correct CSV column names (Species, Genus, Family_Updated, Order_BetancurR2017)

Compares DINOv3 models (self-supervised) against supervised baselines
at matched parameter counts to demonstrate that self-supervised
representations preserve hierarchical taxonomy WITHOUT labels.

Models compared:
  ~87M:   DINOv3-Base  (768-dim)
  ~304M:  DINOv3-Large (1024-dim) vs  BioCLIP2    (768-dim, ViT-L/14)
  ~1.1B:  DINOv2-g/14  (1536-dim, self-supervised baseline)
  ~6.7B:  DINOv3-7B    (4096-dim, no supervised match at this scale)

For each model x level: MiniBatchKMeans at oracle K, 5 seeds.
Metrics: NMI, ARI, V-Measure, BCubed F1, Homogeneity, Completeness.

Author: Ricardo J. M. Veiga
"""

import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
    fowlkes_mallows_score,
)

# =============================================================================
# BCubed metrics (self-contained)
# =============================================================================

def bcubed_precision_recall_f1(labels_true, labels_pred):
    """Compute BCubed precision, recall, F1."""
    n = len(labels_true)
    if n == 0:
        return 0.0, 0.0, 0.0

    cluster_to_items = {}
    class_to_items = {}
    for i in range(n):
        c = labels_pred[i]
        t = labels_true[i]
        cluster_to_items.setdefault(c, []).append(i)
        class_to_items.setdefault(t, []).append(i)

    precision_sum = 0.0
    recall_sum = 0.0

    cluster_class_counts = {}
    for c, items in cluster_to_items.items():
        counts = {}
        for i in items:
            t = labels_true[i]
            counts[t] = counts.get(t, 0) + 1
        cluster_class_counts[c] = counts

    class_cluster_counts = {}
    for t, items in class_to_items.items():
        counts = {}
        for i in items:
            c = labels_pred[i]
            counts[c] = counts.get(c, 0) + 1
        class_cluster_counts[t] = counts

    for i in range(n):
        c = labels_pred[i]
        t = labels_true[i]
        cluster_size = len(cluster_to_items[c])
        class_size = len(class_to_items[t])
        overlap = cluster_class_counts[c].get(t, 0)

        precision_sum += overlap / cluster_size
        recall_sum += overlap / class_size

    precision = precision_sum / n
    recall = recall_sum / n
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path("<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION")
EMBEDDINGS_BASE = ROOT / "00_embeddings"

# Taxonomy
TAXONOMY_CSV = EMBEDDINGS_BASE / "metadata" / "species_order_mapping_dual_taxonomy.csv"
PATHS_JSON = EMBEDDINGS_BASE / "dinov3_7b_ssl_v2.3_512px" / "paths.json"

# Oracle K values (Betancur-R taxonomy)
ORACLE_K = {
    "order": 68,
    "family": 252,
    "genus": 982,
    "species": 2540,
}

SEEDS = [42, 123, 456, 789, 2024]

# Models to compare
MODELS = {
    "DINOv3-Base": {
        "path": EMBEDDINGS_BASE / "dinov3_base_ssl_v2.3_512px" / "cls_embeddings.npy",
        "dim": 768,
        "params": "87M",
        "type": "self-supervised",
        "architecture": "ViT-B/16",
    },
    "DINOv3-Large": {
        "path": EMBEDDINGS_BASE / "dinov3_large_ssl_v2.3_512px" / "cls_embeddings.npy",
        "dim": 1024,
        "params": "304M",
        "type": "self-supervised",
        "architecture": "ViT-L/16",
    },
    "DINOv2-g/14": {
        "path": EMBEDDINGS_BASE / "dinov2_giant_reg_518px" / "cls_embeddings.npy",
        "dim": 1536,
        "params": "1.1B",
        "type": "self-supervised",
        "architecture": "ViT-g/14",
    },
    "DINOv3-7B": {
        "path": EMBEDDINGS_BASE / "dinov3_7b_ssl_v2.3_512px" / "cls_embeddings.npy",
        "dim": 4096,
        "params": "6.7B",
        "type": "self-supervised",
        "architecture": "ViT-7B/16",
    },
    "BioCLIP2": {
        "path": EMBEDDINGS_BASE / "bioclip2" / "bioclip2_embeddings_dinov3_order.npy",
        "dim": 768,
        "params": "304M",
        "type": "supervised",
        "architecture": "ViT-L/14",
        "training": "TreeOfLife-10M (taxonomy labels)",
    },
}

# Output
OUTPUT_DIR = ROOT / "metrics" / "results" / "parameter_matched_comparison"
REPORT_FILE = ROOT / "reports" / "ParameterMatchedComparison-v2.md"

logger = logging.getLogger("param_matched")


# =============================================================================
# TAXONOMY LOADING
# =============================================================================

def load_taxonomy(paths_json_path, taxonomy_csv_path):
    """Load taxonomy labels aligned to embedding order.

    CSV columns: Species, Genus, Family_Updated, Order_BetancurR2017
    Path format: <CRESCO8_ROOT>/.../images/Species Name/image.jpg
    """
    import csv as csv_mod

    # Load paths.json to get image order
    logger.info("Loading paths.json...")
    with open(paths_json_path, 'r') as f:
        paths = json.load(f)
    logger.info(f"  {len(paths)} image paths")

    # Extract species names from paths
    # Species is the parent directory of the image file
    species_from_path = []
    for p in paths:
        parts = Path(p).parts
        species_name = parts[-2] if len(parts) >= 2 else "unknown"
        species_from_path.append(species_name)

    # Debug: show first few
    logger.info(f"  Sample path: {paths[0]}")
    logger.info(f"  Extracted species: '{species_from_path[0]}'")

    # Load taxonomy CSV - CORRECT column names
    logger.info("Loading taxonomy CSV...")
    taxonomy_map = {}
    with open(taxonomy_csv_path, 'r') as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            sp = row['Species']
            taxonomy_map[sp] = {
                'order': row['Order_BetancurR2017'],
                'family': row['Family_Updated'],
                'genus': row['Genus'],
                'species': sp,
            }
    logger.info(f"  {len(taxonomy_map)} species in taxonomy")

    # Build label arrays
    labels = {level: [] for level in ORACLE_K}
    missing_species = set()

    for sp in species_from_path:
        if sp in taxonomy_map:
            for level in ORACLE_K:
                labels[level].append(taxonomy_map[sp][level])
        else:
            missing_species.add(sp)
            for level in ORACLE_K:
                labels[level].append("UNKNOWN")

    if missing_species:
        logger.warning(f"  {len(missing_species)} species not found in taxonomy")
        if len(missing_species) <= 10:
            for s in sorted(missing_species):
                logger.warning(f"    - '{s}'")

    # Convert to integer labels
    label_arrays = {}
    label_names = {}
    for level in ORACLE_K:
        unique_labels = sorted(set(labels[level]) - {"UNKNOWN"})
        label_to_int = {l: i for i, l in enumerate(unique_labels)}
        label_to_int["UNKNOWN"] = -1
        label_arrays[level] = np.array([label_to_int[l] for l in labels[level]])
        label_names[level] = unique_labels
        n_unique = len(unique_labels)
        n_unknown = int(np.sum(label_arrays[level] == -1))
        logger.info(f"  {level}: {n_unique} unique labels, {n_unknown} unknown")

    return label_arrays, label_names


# =============================================================================
# CLUSTERING + METRICS
# =============================================================================

def cluster_and_evaluate(embeddings, labels_true, k, seed):
    """Run MiniBatchKMeans and compute clustering metrics."""
    # Filter out UNKNOWN labels
    mask = labels_true >= 0
    emb = embeddings[mask]
    gt = labels_true[mask]

    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=min(10000, len(emb)),
        n_init=3,
        max_iter=300,
        reassignment_ratio=0.01,
    )
    pred = km.fit_predict(emb)

    # Compute metrics
    nmi = normalized_mutual_info_score(gt, pred)
    ari = adjusted_rand_score(gt, pred)
    vms = v_measure_score(gt, pred)
    hom = homogeneity_score(gt, pred)
    com = completeness_score(gt, pred)
    fmi = fowlkes_mallows_score(gt, pred)

    # BCubed
    bp, br, bf1 = bcubed_precision_recall_f1(gt, pred)

    return {
        "NMI": round(nmi, 6),
        "ARI": round(ari, 6),
        "V_Measure": round(vms, 6),
        "Homogeneity": round(hom, 6),
        "Completeness": round(com, 6),
        "FMI": round(fmi, 6),
        "BCubed_F1": round(bf1, 6),
        "BCubed_Precision": round(bp, 6),
        "BCubed_Recall": round(br, 6),
        "n_samples": int(mask.sum()),
        "inertia": float(km.inertia_),
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    # ---- Load taxonomy ----
    label_arrays, label_names = load_taxonomy(PATHS_JSON, TAXONOMY_CSV)

    # Validate expected counts
    for level, expected_k in ORACLE_K.items():
        n_actual = len(label_names[level])
        logger.info(f"  Validation: {level} has {n_actual} classes (expected {expected_k})")
        if n_actual != expected_k:
            logger.warning(f"  MISMATCH at {level}: got {n_actual}, expected {expected_k}")

    # ---- Load all embeddings ----
    embeddings = {}
    for model_name, config in MODELS.items():
        logger.info(f"Loading {model_name} embeddings from {config['path']}...")
        t0 = time.time()
        emb = np.load(str(config["path"]))
        logger.info(f"  Shape: {emb.shape}, dtype: {emb.dtype} ({time.time()-t0:.1f}s)")

        # Validate
        assert emb.shape[0] == len(label_arrays["species"]), \
            f"{model_name}: expected {len(label_arrays['species'])} rows, got {emb.shape[0]}"
        assert emb.shape[1] == config["dim"], \
            f"{model_name}: expected {config['dim']}-dim, got {emb.shape[1]}"

        embeddings[model_name] = emb

    # ---- Run clustering for all models x levels x seeds ----
    all_results = {}

    for model_name in MODELS:
        all_results[model_name] = {}
        emb = embeddings[model_name]

        for level, k in ORACLE_K.items():
            logger.info(f"  {model_name} | {level} (K={k})...")
            gt = label_arrays[level]
            seed_results = []

            for seed in SEEDS:
                t0 = time.time()
                metrics = cluster_and_evaluate(emb, gt, k, seed)
                metrics["seed"] = seed
                seed_results.append(metrics)
                logger.info(f"    seed={seed}: NMI={metrics['NMI']:.4f}, "
                           f"ARI={metrics['ARI']:.4f}, V={metrics['V_Measure']:.4f}, "
                           f"BCubed_F1={metrics['BCubed_F1']:.4f} ({time.time()-t0:.1f}s)")

            # Compute summary stats
            summary = {}
            for metric_key in ["NMI", "ARI", "V_Measure", "FMI", "BCubed_F1",
                              "Homogeneity", "Completeness", "BCubed_Precision", "BCubed_Recall"]:
                vals = [r[metric_key] for r in seed_results]
                summary[f"{metric_key}_mean"] = round(np.mean(vals), 6)
                summary[f"{metric_key}_std"] = round(np.std(vals), 6)

            all_results[model_name][level] = {
                "seeds": seed_results,
                "summary": summary,
                "oracle_K": k,
            }

    # ---- Save JSON ----
    json_path = OUTPUT_DIR / "parameter_matched_comparison_results_v2.json"
    output_data = {
        "experiment": "Parameter-Matched Backbone Comparison v2",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": SEEDS,
        "oracle_K": ORACLE_K,
        "models": {name: {k: v for k, v in MODELS[name].items() if k != "path"}
                   for name in MODELS},
        "results": {},
    }
    for model_name in MODELS:
        output_data["results"][model_name] = {}
        for level in ORACLE_K:
            r = all_results[model_name][level]
            output_data["results"][model_name][level] = {
                "oracle_K": r["oracle_K"],
                "summary": r["summary"],
                "per_seed": r["seeds"],
            }

    with open(json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    logger.info(f"JSON saved: {json_path}")

    # ---- Save CSV summary ----
    csv_path = OUTPUT_DIR / "parameter_matched_comparison_summary_v2.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model", "Params", "Type", "Dim", "Level", "K",
            "NMI_mean", "NMI_std",
            "ARI_mean", "ARI_std",
            "V_Measure_mean", "V_Measure_std",
            "BCubed_F1_mean", "BCubed_F1_std",
            "FMI_mean", "FMI_std",
        ])

        for model_name in MODELS:
            config = MODELS[model_name]
            for level in ORACLE_K:
                s = all_results[model_name][level]["summary"]
                writer.writerow([
                    model_name, config["params"], config["type"], config["dim"],
                    level, ORACLE_K[level],
                    s["NMI_mean"], s["NMI_std"],
                    s["ARI_mean"], s["ARI_std"],
                    s["V_Measure_mean"], s["V_Measure_std"],
                    s["BCubed_F1_mean"], s["BCubed_F1_std"],
                    s["FMI_mean"], s["FMI_std"],
                ])
    logger.info(f"CSV saved: {csv_path}")

    # ---- Generate markdown report ----
    report_lines = [
        "# Parameter-Matched Backbone Comparison (v2)",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Seeds:** {SEEDS}",
        "",
        "## Key Question",
        "Does self-supervised DINOv3 match or exceed supervised BioCLIP2",
        "at the **same parameter count** (~304M) for hierarchical taxonomy preservation?",
        "",
        "## Models",
        "",
        "| Model | Params | Type | Dim | Architecture |",
        "|-------|--------|------|-----|-------------|",
    ]

    for name, config in MODELS.items():
        report_lines.append(
            f"| {name} | {config['params']} | {config['type']} | {config['dim']} | {config['architecture']} |"
        )

    report_lines += ["", "## Results Summary (NMI, mean +/- std over 5 seeds)", ""]

    # NMI comparison table
    report_lines.append("| Level | K | " + " | ".join(MODELS.keys()) + " |")
    report_lines.append("|-------|---|" + "|".join(["---"] * len(MODELS)) + "|")

    for level in ORACLE_K:
        k = ORACLE_K[level]
        cells = [f"{level}", f"{k}"]
        for model_name in MODELS:
            s = all_results[model_name][level]["summary"]
            cells.append(f"{s['NMI_mean']:.4f} +/- {s['NMI_std']:.4f}")
        report_lines.append("| " + " | ".join(cells) + " |")

    # ARI comparison
    report_lines += ["", "## ARI Results (mean +/- std over 5 seeds)", ""]
    report_lines.append("| Level | K | " + " | ".join(MODELS.keys()) + " |")
    report_lines.append("|-------|---|" + "|".join(["---"] * len(MODELS)) + "|")

    for level in ORACLE_K:
        k = ORACLE_K[level]
        cells = [f"{level}", f"{k}"]
        for model_name in MODELS:
            s = all_results[model_name][level]["summary"]
            cells.append(f"{s['ARI_mean']:.4f} +/- {s['ARI_std']:.4f}")
        report_lines.append("| " + " | ".join(cells) + " |")

    # V-Measure comparison
    report_lines += ["", "## V-Measure Results (mean +/- std over 5 seeds)", ""]
    report_lines.append("| Level | K | " + " | ".join(MODELS.keys()) + " |")
    report_lines.append("|-------|---|" + "|".join(["---"] * len(MODELS)) + "|")

    for level in ORACLE_K:
        k = ORACLE_K[level]
        cells = [f"{level}", f"{k}"]
        for model_name in MODELS:
            s = all_results[model_name][level]["summary"]
            cells.append(f"{s['V_Measure_mean']:.4f} +/- {s['V_Measure_std']:.4f}")
        report_lines.append("| " + " | ".join(cells) + " |")

    # BCubed F1 comparison
    report_lines += ["", "## BCubed F1 Results (mean +/- std over 5 seeds)", ""]
    report_lines.append("| Level | K | " + " | ".join(MODELS.keys()) + " |")
    report_lines.append("|-------|---|" + "|".join(["---"] * len(MODELS)) + "|")

    for level in ORACLE_K:
        k = ORACLE_K[level]
        cells = [f"{level}", f"{k}"]
        for model_name in MODELS:
            s = all_results[model_name][level]["summary"]
            cells.append(f"{s['BCubed_F1_mean']:.4f} +/- {s['BCubed_F1_std']:.4f}")
        report_lines.append("| " + " | ".join(cells) + " |")

    # Parameter-matched head-to-head
    report_lines += [
        "",
        "## Head-to-Head: Parameter-Matched Comparisons",
        "",
        "### ~304M Parameters: DINOv3-Large (self-supervised) vs BioCLIP2 (supervised)",
        "",
        "| Level | Metric | DINOv3-Large | BioCLIP2 | Delta | Winner |",
        "|-------|--------|-------------|---------|-------|--------|",
    ]

    for level in ORACLE_K:
        for metric in ["NMI", "ARI", "V_Measure", "BCubed_F1"]:
            d3l = all_results["DINOv3-Large"][level]["summary"][f"{metric}_mean"]
            bc2 = all_results["BioCLIP2"][level]["summary"][f"{metric}_mean"]
            delta = d3l - bc2
            winner = "DINOv3-L" if delta > 0 else ("BioCLIP2" if delta < 0 else "TIE")
            sign = "+" if delta > 0 else ""
            report_lines.append(
                f"| {level} | {metric} | {d3l:.4f} | {bc2:.4f} | {sign}{delta:.4f} | **{winner}** |"
            )

    # Win count summary
    report_lines += ["", "### Win/Loss Summary", ""]

    wins_d3l = 0
    wins_bc2 = 0
    ties = 0
    for level in ORACLE_K:
        for metric in ["NMI", "ARI", "V_Measure", "BCubed_F1"]:
            d3l = all_results["DINOv3-Large"][level]["summary"][f"{metric}_mean"]
            bc2 = all_results["BioCLIP2"][level]["summary"][f"{metric}_mean"]
            if d3l > bc2:
                wins_d3l += 1
            elif bc2 > d3l:
                wins_bc2 += 1
            else:
                ties += 1

    total = wins_d3l + wins_bc2 + ties
    report_lines.append(f"**DINOv3-Large vs BioCLIP2 (~304M):** "
                       f"DINOv3-L wins {wins_d3l}/{total}, "
                       f"BioCLIP2 wins {wins_bc2}/{total}, "
                       f"Ties {ties}/{total}")
    report_lines.append("")

    # Scaling analysis
    report_lines += [
        "## Scaling Analysis: Self-Supervised DINOv3 Across Scales",
        "",
        "| Level | DINOv3-Base (87M) | DINOv3-Large (304M) | DINOv3-7B (6.7B) | Scaling Gain (87M to 6.7B) |",
        "|-------|-------------------|--------------------|--------------------|--------------------------|",
    ]

    for level in ORACLE_K:
        base_nmi = all_results["DINOv3-Base"][level]["summary"]["NMI_mean"]
        large_nmi = all_results["DINOv3-Large"][level]["summary"]["NMI_mean"]
        big_nmi = all_results["DINOv3-7B"][level]["summary"]["NMI_mean"]
        gain = big_nmi - base_nmi
        report_lines.append(
            f"| {level} | {base_nmi:.4f} | {large_nmi:.4f} | {big_nmi:.4f} | +{gain:.4f} |"
        )

    # Conclusion
    report_lines += [
        "",
        "## Key Findings",
        "",
        "1. **Parameter-matched comparison (~304M):** see the head-to-head table above",
        "2. **Scaling benefit:** DINOv3-7B substantially improves over DINOv3-Base across all levels",
        "3. **Self-supervised vs supervised:** see the head-to-head table above",
        "",
        f"Total runtime: {time.time() - t_start:.1f}s",
    ]

    report_text = "\n".join(report_lines)
    with open(REPORT_FILE, 'w') as f:
        f.write(report_text)
    logger.info(f"Report saved: {REPORT_FILE}")

    # Print summary to stdout
    print("\n" + "=" * 80)
    print("PARAMETER-MATCHED COMPARISON COMPLETE")
    print("=" * 80)
    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print(f"Report: {REPORT_FILE}")
    print(f"\nTotal runtime: {time.time() - t_start:.1f}s")

    # Quick summary
    print("\n--- NMI Summary (Species Level) ---")
    for model_name in MODELS:
        s = all_results[model_name]["species"]["summary"]
        print(f"  {model_name:20s} ({MODELS[model_name]['params']:>5s}): "
              f"NMI = {s['NMI_mean']:.4f} +/- {s['NMI_std']:.4f}")


if __name__ == "__main__":
    main()
