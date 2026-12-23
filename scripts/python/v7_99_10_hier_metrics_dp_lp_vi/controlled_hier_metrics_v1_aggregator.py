#!/usr/bin/env python3
"""
controlled_hier_metrics_v1_aggregator.py
=========================================

Reads all per-task JSON files written by controlled_hier_metrics_v1_worker.py,
produces:
  1. CSV  : backbone x dataset x level x metric table
  2. JSON : aggregated medians + IQR (for DINOv3-7B multi-seed variance)
  3. LaTeX: table fragment for Tab. S24 of the supplementary material

Expected input pattern:
  <RUN_DIR>/metrics_b<backbone_key>_<dataset>_s<seed>.json

Usage:
    python3 -u controlled_hier_metrics_v1_aggregator.py \
        --run-dir PATH/v1_runs \
        --output-dir PATH

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# ============================================================================
# BACKBONE DISPLAY ORDER & LABELS
# ============================================================================

BACKBONE_ORDER = [
    ("splus",    "DINOv3-S+"),
    ("base",     "DINOv3-Base"),
    ("large",    "DINOv3-Large"),
    ("hplus",    "DINOv3-H+"),
    ("7b",       "DINOv3-7B"),
    ("dinov2g",  "DINOv2-g/14"),
    ("bioclip2", "BioCLIP-2"),
    ("bioclip",  "BioCLIP"),
]

DATASET_ORDER = ["fish"]

FISH_LEVELS = ["order", "family", "genus", "species"]

METRICS = ["dendrogram_purity", "leaf_purity", "variation_of_information_nats"]
METRIC_LABELS = {"dendrogram_purity": "DP", "leaf_purity": "LP",
                 "variation_of_information_nats": "VI (nats)"}

# Canonical single seed used for non-multi-seed backbones
PRIMARY_SEED = 42


# ============================================================================
# LOAD ALL RUN JSONs
# ============================================================================

def load_runs(run_dir):
    """
    Returns: dict (backbone_key, dataset, seed) -> result dict
    """
    run_dir = Path(run_dir)
    runs = {}
    json_files = sorted(run_dir.glob("metrics_b*.json"))
    if not json_files:
        print(f"WARNING: No JSON files found in {run_dir}", flush=True)
        return runs

    print(f"Found {len(json_files)} result files.", flush=True)
    for jf in json_files:
        try:
            with open(jf) as f:
                d = json.load(f)
            key = (d["backbone_key"], d["dataset"], d["seed"])
            runs[key] = d
            print(f"  Loaded: {jf.name}", flush=True)
        except Exception as e:
            print(f"  ERROR loading {jf.name}: {e}", flush=True)
    return runs


# ============================================================================
# BUILD AGGREGATED TABLE
# ============================================================================

def aggregate(runs):
    """
    For each (backbone, dataset) pair, collect all seeds and compute:
      - median and IQR for each metric x level
      - single-seed value for backbones with only seed=42
    Returns: dict (backbone_key, dataset) -> {level -> {metric -> {median, iqr, seeds, n}}}
    """
    # Group by (backbone_key, dataset)
    grouped = defaultdict(list)
    for (bkey, ds, seed), d in runs.items():
        grouped[(bkey, ds)].append((seed, d))

    agg = {}
    for (bkey, ds), seed_list in grouped.items():
        agg[(bkey, ds)] = {}
        levels = FISH_LEVELS
        for level in levels:
            agg[(bkey, ds)][level] = {}
            for metric in METRICS:
                values = []
                for seed, d in seed_list:
                    v = d["results"].get(level, {}).get(metric, None)
                    if v is not None and not (isinstance(v, float) and
                                              (v != v)):  # NaN check
                        values.append(float(v))
                if values:
                    arr = np.array(values)
                    agg[(bkey, ds)][level][metric] = {
                        "median": float(np.median(arr)),
                        "iqr": float(np.percentile(arr, 75) -
                                     np.percentile(arr, 25)),
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr)),
                        "seeds": sorted([s for s, _ in seed_list]),
                        "n": len(arr),
                        "values": arr.tolist(),
                    }
                else:
                    agg[(bkey, ds)][level][metric] = None
    return agg


# ============================================================================
# WRITE CSV
# ============================================================================

def write_csv(agg, output_path):
    """Flat CSV: backbone, dataset, level, metric, n, median, iqr, mean, std."""
    rows = []
    for bkey, bb_label in BACKBONE_ORDER:
        for ds in DATASET_ORDER:
            if (bkey, ds) not in agg:
                continue
            levels = FISH_LEVELS
            for level in levels:
                for metric in METRICS:
                    entry = agg[(bkey, ds)][level].get(metric)
                    if entry is None:
                        continue
                    rows.append({
                        "backbone": bb_label,
                        "backbone_key": bkey,
                        "dataset": ds,
                        "level": level,
                        "metric": METRIC_LABELS[metric],
                        "n_seeds": entry["n"],
                        "median": f"{entry['median']:.4f}",
                        "iqr": f"{entry['iqr']:.4f}",
                        "mean": f"{entry['mean']:.4f}",
                        "std": f"{entry['std']:.4f}",
                    })

    fieldnames = ["backbone", "backbone_key", "dataset", "level", "metric",
                  "n_seeds", "median", "iqr", "mean", "std"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV saved: {output_path} ({len(rows)} rows)", flush=True)


# ============================================================================
# WRITE JSON
# ============================================================================

def write_json(agg, output_path):
    # Convert defaultdict / numpy to plain types for JSON serialisation
    out = {}
    for (bkey, ds), levels_dict in agg.items():
        k = f"{bkey}__{ds}"
        out[k] = {}
        for level, metrics_dict in levels_dict.items():
            out[k][level] = {}
            for metric, entry in metrics_dict.items():
                out[k][level][metric] = entry  # already plain types
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"JSON saved: {output_path}", flush=True)


# ============================================================================
# WRITE LaTeX TABLE
# ============================================================================

_LEVEL_TEX = {
    "order": "Order", "family": "Family", "genus": "Genus", "species": "Species",
}
_METRIC_TEX = {
    "dendrogram_purity": r"DP $\uparrow$",
    "leaf_purity": r"LP $\uparrow$",
    "variation_of_information_nats": r"VI (nats) $\downarrow$",
}


def write_latex(agg, output_path, dataset="fish"):
    """
    LaTeX table: rows = backbones, columns = level x metric (DP / LP / VI).
    Formatted as median (IQR) for multi-seed; single value for 1-seed runs.
    Best value per column is bolded.
    """
    levels = FISH_LEVELS
    metrics_show = ["dendrogram_purity", "leaf_purity",
                    "variation_of_information_nats"]

    # Collect all values per (level, metric) to find best
    best_val = {}  # (level, metric) -> best float
    for bkey, _ in BACKBONE_ORDER:
        if (bkey, dataset) not in agg:
            continue
        for level in levels:
            for metric in metrics_show:
                entry = agg[(bkey, dataset)][level].get(metric)
                if entry is None:
                    continue
                v = entry["median"]
                key = (level, metric)
                if key not in best_val:
                    best_val[key] = v
                else:
                    if metric == "variation_of_information_nats":
                        best_val[key] = min(best_val[key], v)
                    else:
                        best_val[key] = max(best_val[key], v)

    n_level_cols = len(levels)
    n_metric_cols = len(metrics_show)
    n_cols = 1 + n_level_cols * n_metric_cols

    col_spec = "l" + "c" * (n_level_cols * n_metric_cols)

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(
        r"\caption{Hierarchical evaluation metrics (DP, LP, VI) across all "
        r"backbones on the Fish dataset. DP = Dendrogram Purity; "
        r"LP = Leaf Purity; VI = Variation of Information (nats). "
        r"DINOv3-7B reports median across 5 seeds (42, 123, 456, 789, 1024); "
        r"all other backbones use seed 42.}"
    )
    lines.append(r"\label{tab:hier_metrics_" + dataset + r"}")
    lines.append(r"\begin{tabular}{" + col_spec + r"}")
    lines.append(r"\toprule")

    # Header row 1: level names spanning 3 cols each
    header1 = [r"\textbf{Backbone}"]
    for level in levels:
        header1.append(r"\multicolumn{" + str(n_metric_cols) + r"}{c}{"
                       + _LEVEL_TEX.get(level, level.capitalize()) + r"}")
    lines.append(" & ".join(header1) + r" \\")

    # Cmidrule separators under each level group
    cmidrules = []
    for i, level in enumerate(levels):
        start = 2 + i * n_metric_cols
        end = start + n_metric_cols - 1
        cmidrules.append(r"\cmidrule(lr){" + str(start) + r"-" + str(end) + r"}")
    lines.append(" ".join(cmidrules))

    # Header row 2: metric names
    header2 = [""]
    for level in levels:
        for metric in metrics_show:
            header2.append(_METRIC_TEX[metric])
    lines.append(" & ".join(header2) + r" \\")
    lines.append(r"\midrule")

    # Data rows
    for bkey, bb_label in BACKBONE_ORDER:
        if (bkey, dataset) not in agg:
            continue
        row_cells = [bb_label]
        for level in levels:
            for metric in metrics_show:
                entry = agg[(bkey, dataset)][level].get(metric)
                if entry is None:
                    row_cells.append("--")
                    continue
                v = entry["median"]
                iqr = entry["iqr"]
                is_best = abs(v - best_val.get((level, metric), float("inf"))) < 1e-9
                # Format
                if entry["n"] > 1:
                    cell = f"{v:.3f}" + r" {\scriptsize " + f"({iqr:.3f})" + r"}"
                else:
                    cell = f"{v:.3f}"
                if is_best:
                    cell = r"\textbf{" + cell + r"}"
                row_cells.append(cell)
        lines.append(" & ".join(row_cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"LaTeX saved: {output_path}", flush=True)


# ============================================================================
# MAIN
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Aggregate hier metrics results")
    p.add_argument("--run-dir", required=True,
                   help="Directory containing per-task metrics_b*.json files")
    p.add_argument("--output-dir", required=True,
                   help="Directory for aggregated outputs")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading runs from: {run_dir}", flush=True)
    runs = load_runs(run_dir)

    if not runs:
        print("No completed runs found. Exiting.", flush=True)
        sys.exit(1)

    print(f"\nLoaded {len(runs)} runs.", flush=True)
    agg = aggregate(runs)

    # Write outputs
    csv_path = out_dir / "v1_aggregated.csv"
    json_path = out_dir / "v1_aggregated.json"
    tex_fish_path = out_dir / "v1_aggregated_fish.tex"

    write_csv(agg, csv_path)
    write_json(agg, json_path)
    write_latex(agg, tex_fish_path, dataset="fish")

    # Print summary to stdout
    print("\n" + "="*70, flush=True)
    print("AGGREGATION SUMMARY", flush=True)
    print("="*70, flush=True)
    for bkey, bb_label in BACKBONE_ORDER:
        for ds in DATASET_ORDER:
            if (bkey, ds) not in agg:
                continue
            levels = FISH_LEVELS
            print(f"\n{bb_label} ({ds}):", flush=True)
            # Print species-level metrics
            level_show = "species"
            if level_show in levels:
                for metric in METRICS:
                    entry = agg[(bkey, ds)][level_show].get(metric)
                    if entry:
                        ml = METRIC_LABELS[metric]
                        print(f"  [{level_show}] {ml}: "
                              f"median={entry['median']:.4f} "
                              f"IQR={entry['iqr']:.4f} "
                              f"(n={entry['n']})", flush=True)


if __name__ == "__main__":
    main()
