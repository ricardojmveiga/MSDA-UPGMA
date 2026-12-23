#!/usr/bin/env python3
"""Dataset statistics of Tab. 1 (classes and images per class at each taxonomic level).

Reads the per-image label arrays shipped in
`results/manuscript_results/shared_data/ground_truth/` and prints, for each level, the
number of classes, the minimum, median, mean and maximum number of images per class,
and the Gini coefficient of the class sizes. The Order level is reported under both
classifications (Betancur-R and ECoF); the other levels are the same under both.

Written for this repository from the shipped label arrays. It needs only numpy.

Usage (from the repository root):
    python scripts/labels_and_tables/dataset_statistics_table.py
    python scripts/labels_and_tables/dataset_statistics_table.py --json out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GT_DIR = ROOT / "results" / "manuscript_results" / "shared_data" / "ground_truth"

# (row label, label array)
ROWS = [
    ("Order (Betancur-R)", "ground_truth_order.npy"),
    ("Order (ECoF)", "ground_truth_order_ecof.npy"),
    ("Family", "ground_truth_family.npy"),
    ("Genus", "ground_truth_genus.npy"),
    ("Species", "ground_truth_species.npy"),
]


def gini(sizes: np.ndarray) -> float:
    """Gini coefficient of the class sizes (0 = balanced, 1 = maximal inequality)."""
    c = np.sort(sizes.astype(np.float64))
    n = c.size
    return float(2.0 * np.sum(np.arange(1, n + 1) * c) / (n * c.sum()) - (n + 1) / n)


def level_statistics(labels: np.ndarray) -> dict:
    _, sizes = np.unique(labels, return_counts=True)
    return {
        "n_images": int(labels.size),
        "K": int(sizes.size),
        "min": int(sizes.min()),
        "median": float(np.median(sizes)),
        "mean": float(sizes.mean()),
        "max": int(sizes.max()),
        "gini": gini(sizes),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dir", type=Path, default=GT_DIR, help="folder with the ground_truth_*.npy arrays")
    ap.add_argument("--json", type=Path, default=None, help="also write the statistics to this JSON file")
    args = ap.parse_args()

    out = {}
    print(f"{'Level':<20}{'K':>6}{'Min':>6}{'Median':>9}{'Mean':>9}{'Max':>9}{'Gini':>7}")
    for label, fname in ROWS:
        s = level_statistics(np.load(args.gt_dir / fname, allow_pickle=False))
        out[label] = s
        print(f"{label:<20}{s['K']:>6}{s['min']:>6}{s['median']:>9.1f}{s['mean']:>9.1f}{s['max']:>9}{s['gini']:>7.3f}")
    n = {s["n_images"] for s in out.values()}
    assert len(n) == 1, "the label arrays differ in length"
    print(f"images: {n.pop():,}")
    if args.json is not None:
        args.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
