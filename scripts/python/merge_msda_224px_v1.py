#!/usr/bin/env python3
"""
Merge MSDA v10 Results -- 224px Resolution Control
===================================================

Paper:  Emergent Hierarchical Taxonomy in Self-Supervised Vision Transformer
        Embeddings: Evidence at the Scale of Thousands of Fish Species
Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)

Purpose
-------
Reads the 5 per-seed MSDA JSON outputs (msda_224px_seed{42,123,456,789,2024}.json)
produced by the array job (slurm_msda_224px_array_v1.sh), aggregates statistics,
and writes a single combined JSON (msda_224px_combined.json) with:

  - Per-level K statistics: median, mean, std, min, max (across seeds)
  - Bootstrap 95% CI on median discovered K (10,000 bootstrap replicates)
  - Per-level percent errors vs oracle K (order=68, family=252, genus=982)
  - Bootstrap 95% CI on median error
  - L* distribution (histogram of discovered number of levels)
  - GO/NO-GO rate (seed passes if all three levels <20% error)
  - Full per-seed results appended for traceability

Also prints a human-readable summary table (suitable for copying into the
manuscript or a Jupyter notebook).

Usage
-----
  # After all 5 array tasks finish:
  python3 merge_msda_224px_v1.py

  # With custom input/output paths:
  python3 merge_msda_224px_v1.py --input-dir /path/to/msda_results \
      --output /path/to/msda_224px_combined.json

  # Partial merge (e.g., only 3 seeds finished):
  python3 merge_msda_224px_v1.py --allow-partial

Author: Ricardo J. M. Veiga
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# CONFIGURATION
# =============================================================================

SEEDS = [42, 123, 456, 789, 2024]

DEFAULT_INPUT_DIR = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/224px_resolution_control/msda_results"
)

DEFAULT_OUTPUT = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/224px_resolution_control/msda_results/msda_224px_combined.json"
)

ORACLE_K = {
    "order": 68,
    "family": 252,
    "genus": 982,
    "species": 2540,
}

GO_THRESHOLD = 20.0  # percent error threshold for Order/Family/Genus


# =============================================================================
# BOOTSTRAP CI
# =============================================================================

def bootstrap_median_ci(
    values: np.ndarray,
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, Optional[float], Optional[float]]:
    """Bootstrap 95% CI for the median (identical to msda_v10_canonical.py)."""
    rng = np.random.RandomState(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 3:
        return float(np.median(values)), None, None

    medians = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = values[rng.choice(n, n, replace=True)]
        medians[i] = np.median(sample)

    medians.sort()
    alpha = (1 - ci) / 2
    lo_idx = int(alpha * n_bootstrap)
    hi_idx = int((1 - alpha) * n_bootstrap)
    return float(np.median(values)), float(medians[lo_idx]), float(medians[hi_idx])


# =============================================================================
# AGGREGATION (matches aggregate_results() in msda_v10_canonical.py)
# =============================================================================

def aggregate_per_seed_results(
    per_seed: List[Dict[str, Any]],
    oracle_K: Dict[str, int],
    go_threshold: float = GO_THRESHOLD,
) -> Dict[str, Any]:
    """
    Compute aggregate statistics over all per-seed results.

    Mirrors msda_v10_canonical.py::aggregate_results() but operates on the
    already-run results loaded from JSON files.
    """
    valid = [r for r in per_seed if r.get("status") == "OK"]

    agg: Dict[str, Any] = {
        "n_total": len(per_seed),
        "n_valid": len(valid),
        "n_failed": len(per_seed) - len(valid),
    }

    if not valid:
        agg["note"] = "no valid seeds"
        return agg

    # L* distribution
    L_vals = [r["L_star"] for r in valid]
    agg["L_distribution"] = dict(Counter(L_vals))
    agg["L_mode"] = int(Counter(L_vals).most_common(1)[0][0])

    # m (bandwidth multiplier) statistics
    m_vals = [r["m"] for r in valid]
    agg["m_stats"] = {
        "mean": round(float(np.mean(m_vals)), 4),
        "std": round(float(np.std(m_vals)), 4),
        "min": round(float(min(m_vals)), 4),
        "max": round(float(max(m_vals)), 4),
    }

    # h_ISJ statistics
    h_vals = [r.get("h_ISJ") for r in valid if r.get("h_ISJ") is not None]
    if h_vals:
        agg["h_ISJ_stats"] = {
            "mean": round(float(np.mean(h_vals)), 6),
            "std": round(float(np.std(h_vals)), 6),
        }

    # Per-level discovered K statistics
    for level in ["order", "family", "genus", "species"]:
        k_vals = [
            r["discovered"][level] for r in valid
            if r.get("discovered", {}).get(level) is not None
        ]
        if k_vals:
            med, ci_lo, ci_hi = bootstrap_median_ci(np.array(k_vals, dtype=float))
            agg[f"K_{level}"] = {
                "median": round(med),
                "mean": round(float(np.mean(k_vals)), 1),
                "std": round(float(np.std(k_vals)), 1),
                "min": int(min(k_vals)),
                "max": int(max(k_vals)),
                "ci_95_lo": round(ci_lo) if ci_lo is not None else None,
                "ci_95_hi": round(ci_hi) if ci_hi is not None else None,
            }

    # Oracle evaluation
    evaluated = [r for r in valid if "errors" in r]
    go_count = sum(1 for r in evaluated if r.get("go") == "GO")
    agg["go_rate"] = f"{go_count}/{len(evaluated)}"
    agg["go_count"] = go_count
    agg["n_evaluated"] = len(evaluated)

    for level in ["order", "family", "genus", "species"]:
        errs = [
            r["errors"].get(level) for r in evaluated
            if r.get("errors", {}).get(level) is not None
        ]
        if errs:
            med, ci_lo, ci_hi = bootstrap_median_ci(np.array(errs))
            agg[f"error_{level}"] = {
                "median": round(med, 2),
                "mean": round(float(np.mean(errs)), 2),
                "std": round(float(np.std(errs)), 2),
                "min": round(float(min(errs)), 2),
                "max": round(float(max(errs)), 2),
                "ci_95_lo": round(ci_lo, 2) if ci_lo is not None else None,
                "ci_95_hi": round(ci_hi, 2) if ci_hi is not None else None,
            }

    no_go = [r for r in evaluated if r.get("go") == "NO-GO"]
    if no_go:
        agg["no_go_seeds"] = [
            {
                "seed": r["seed"],
                "failed_levels": r.get("failed_levels", []),
                "errors": r.get("errors", {}),
                "discovered": r.get("discovered", {}),
            }
            for r in no_go
        ]

    return agg


# =============================================================================
# PRINTING
# =============================================================================

def print_summary(
    combined: Dict[str, Any],
    oracle_K: Dict[str, int],
) -> None:
    """Print human-readable summary to stdout."""
    agg = combined.get("aggregate", {})

    print("=" * 72, flush=True)
    print("MSDA v10 -- 224px Resolution Control -- COMBINED RESULTS", flush=True)
    print("=" * 72, flush=True)
    print(f"Date:        {combined.get('date', '?')}", flush=True)
    print(f"Seeds:       {combined.get('seeds', SEEDS)}", flush=True)
    print(f"Valid:       {agg.get('n_valid', '?')}/{agg.get('n_total', '?')}", flush=True)
    print(f"GO rate:     {agg.get('go_rate', 'N/A')}  (threshold <{GO_THRESHOLD}% on O/F/G)", flush=True)
    print(f"L* mode:     {agg.get('L_mode', '?')}", flush=True)
    print(f"L* dist:     {agg.get('L_distribution', {})}", flush=True)

    if "m_stats" in agg:
        ms = agg["m_stats"]
        print(f"m:           mean={ms['mean']:.3f}, std={ms['std']:.3f}, "
              f"range=[{ms['min']:.3f}, {ms['max']:.3f}]", flush=True)

    print("\n  Level        Oracle   Discovered (median)   Error (median)   GO?", flush=True)
    print("  " + "-" * 62, flush=True)

    for level in ["order", "family", "genus", "species"]:
        oracle_val = oracle_K.get(level, "?")
        k_key = f"K_{level}"
        err_key = f"error_{level}"

        if k_key in agg:
            ks = agg[k_key]
            k_med = ks["median"]
            k_ci = ""
            if ks.get("ci_95_lo") is not None:
                k_ci = f" [{ks['ci_95_lo']}, {ks['ci_95_hi']}]"
        else:
            k_med = "?"
            k_ci = ""

        if err_key in agg:
            es = agg[err_key]
            err_str = f"{es['median']:.1f}%"
            if es.get("ci_95_lo") is not None:
                err_str += f" [{es['ci_95_lo']:.1f}, {es['ci_95_hi']:.1f}]"
            go_str = "GO" if es["median"] <= GO_THRESHOLD else "NO-GO"
        else:
            err_str = "N/A"
            go_str = "N/A"

        if level == "species":
            go_str = "(not evaluated)"

        print(
            f"  {level.capitalize():<10}  {oracle_val:>6}   "
            f"{k_med:>6}{k_ci:<22}  {err_str:<20} {go_str}",
            flush=True,
        )

    print("=" * 72, flush=True)

    # Per-seed table
    print("\nPer-seed details:", flush=True)
    print("  Seed    L*    m      O       F       G       S       GO?  O-err  F-err  G-err", flush=True)
    print("  " + "-" * 78, flush=True)
    for r in combined.get("per_seed", []):
        if r.get("status") != "OK":
            print(f"  {r.get('seed', '?'):>5}  FAILED: {r.get('reason', '?')}", flush=True)
            continue
        disc = r.get("discovered", {})
        errs = r.get("errors", {})
        o_err = f"{errs.get('order','?'):.1f}%" if errs.get("order") is not None else "?"
        f_err = f"{errs.get('family','?'):.1f}%" if errs.get("family") is not None else "?"
        g_err = f"{errs.get('genus','?'):.1f}%" if errs.get("genus") is not None else "?"
        print(
            f"  {r['seed']:>5}  {r['L_star']:>2}  {r['m']:>6.3f}  "
            f"{disc.get('order','?'):>6}  {disc.get('family','?'):>6}  "
            f"{disc.get('genus','?'):>6}  {disc.get('species','?'):>6}  "
            f"{r.get('go','?'):<5}  {o_err:>6}  {f_err:>6}  {g_err:>6}",
            flush=True,
        )

    # Comparison note
    print("\n512px reference (from msda_v10_data_driven.json):", flush=True)
    print("  GO rate: 25/25  |  O-err ~5.9%  |  F-err ~4.0%  |  G-err ~5.3%", flush=True)
    print("  (Betancur-R Oracle: O=68, F=252, G=982)", flush=True)
    print("=" * 72, flush=True)


# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge per-seed MSDA v10 results into a combined JSON.",
    )
    parser.add_argument(
        "--input-dir", type=str, default=DEFAULT_INPUT_DIR,
        help="Directory containing msda_224px_seed*.json files.",
    )
    parser.add_argument(
        "--output", type=str, default=DEFAULT_OUTPUT,
        help="Path for combined output JSON.",
    )
    parser.add_argument(
        "--seeds", type=str, default=",".join(str(s) for s in SEEDS),
        help=f"Comma-separated list of seeds to merge (default: {','.join(str(s) for s in SEEDS)}).",
    )
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="Do not abort if some seed JSON files are missing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    input_dir = Path(args.input_dir)
    output_path = Path(args.output)

    print("=" * 72, flush=True)
    print("merge_msda_224px_v1.py -- Merging per-seed MSDA results", flush=True)
    print("=" * 72, flush=True)
    print(f"Input dir:   {input_dir}", flush=True)
    print(f"Seeds:       {seeds}", flush=True)
    print(f"Output:      {output_path}", flush=True)
    print(f"Date:        {datetime.now().isoformat()}", flush=True)
    print(flush=True)

    # Load per-seed JSONs
    per_seed_results: List[Dict[str, Any]] = []
    missing: List[int] = []

    for seed in seeds:
        json_path = input_dir / f"msda_224px_seed{seed}.json"
        if not json_path.exists():
            print(f"  MISSING: {json_path}", flush=True)
            missing.append(seed)
            continue
        with open(json_path) as f:
            doc = json.load(f)
        result = doc.get("result", doc)  # top-level OR nested under "result"
        per_seed_results.append(result)
        status = result.get("status", "?")
        go = result.get("go", "N/A")
        print(f"  Loaded seed {seed}: status={status}, go={go}", flush=True)

    print(flush=True)

    if missing:
        if args.allow_partial:
            print(f"WARNING: {len(missing)} seeds missing: {missing}. Proceeding with {len(per_seed_results)} seeds.", flush=True)
        else:
            print(
                f"ERROR: {len(missing)} seed file(s) missing: {missing}.\n"
                f"  Use --allow-partial to merge available seeds.\n"
                f"  Or wait for all array tasks to complete.",
                file=sys.stderr,
            )
            sys.exit(1)

    if not per_seed_results:
        print("ERROR: No results to merge.", file=sys.stderr)
        sys.exit(1)

    # Aggregate
    agg = aggregate_per_seed_results(per_seed_results, ORACLE_K, GO_THRESHOLD)

    # Build combined document
    combined: Dict[str, Any] = {
        "method": "MSDA_v10",
        "dataset": "fish_224px",
        "description": (
            "MSDA v10 combined results for 224px CLS embeddings (resolution control). "
            "5 independent seeds, one per SLURM array task."
        ),
        "paper": (
            "Emergent Hierarchical Taxonomy in Self-Supervised Vision Transformer "
            "Embeddings: Evidence at the Scale of Thousands of Fish Species"
        ),
        "date": datetime.now().isoformat(),
        "seeds": [r.get("seed") for r in per_seed_results],
        "oracle_K": ORACLE_K,
        "go_threshold": GO_THRESHOLD,
        "parameters": {
            "n_sigma": 5.0,
            "sigmas": [1.0, 1.5, 2.0, 3.0, 5.0],
            "go_threshold": GO_THRESHOLD,
            "n_log_candidates": 300,
            "k_min": 5,
            "rankme_224px": 2751,
        },
        "aggregate": agg,
        "per_seed": per_seed_results,
        "reference_512px": {
            "note": "512px Fish (DINOv3-7B) canonical MSDA v10 results for comparison",
            "seeds": 25,
            "go_rate": "25/25",
            "error_order_median_pct": 5.9,
            "error_family_median_pct": 4.0,
            "error_genus_median_pct": 5.3,
            "oracle_K": {"order": 68, "family": 252, "genus": 982, "species": 2540},
        },
    }

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(combined, f, indent=2, default=str)
    print(f"Combined results saved: {output_path}", flush=True)

    # Print summary
    print(flush=True)
    print_summary(combined, ORACLE_K)

    # Final GO/NO-GO verdict
    go_count = agg.get("go_count", 0)
    n_eval = agg.get("n_evaluated", 0)
    if n_eval > 0:
        verdict = "GO" if go_count == n_eval else (
            "PARTIAL GO" if go_count > 0 else "NO-GO"
        )
        print(f"\nFINAL VERDICT: {verdict} ({go_count}/{n_eval} seeds pass at <{GO_THRESHOLD}% error)", flush=True)
    print(flush=True)


if __name__ == "__main__":
    main()
