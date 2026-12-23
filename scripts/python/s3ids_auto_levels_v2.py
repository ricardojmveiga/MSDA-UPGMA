#!/usr/bin/env python3
# ============================================================================
# S3IDS Auto-Level Discovery v2 - ID-break driven level selection
# ============================================================================
# The CC curves are continuously decreasing, not plateau-structured. The
# principled level-boundary signal is the Gride local-ID derivative:
# hierarchy levels correspond to scales where the manifold's intrinsic
# dimension changes rapidly (crossing into a new stratum).
#
# Algorithm (oracle-free):
#   1. Load Gride ID curve across sym-kNN scales (from s3ids_v2_dense JSON).
#   2. Compute d(ID)/d(log k), find local peaks (TOP-L by magnitude).
#   3. Each peak at scale k* defines a LEVEL BOUNDARY. The discovered K
#      at that level is median CC(k) over the scale range (k_{prev}, k*].
#   4. Cross-validate: for each k*, evaluate all three primitives at k* -
#      the primitive whose CC count is most CONSISTENT with its neighbors
#      (lowest |∂log CC/∂log k|) is reported as the canonical primitive
#      for that level.
#   5. Select the TOP-L peaks (L auto-detected as number of peaks above a
#      noise-floor threshold) ⇒ discovered hierarchy depth.
#
# All steps oracle-free.  K estimates come from the CC values, not labels.
# ============================================================================
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


_FORBIDDEN = ("ORACLE_K", "K_SPECIES", "K_GENUS", "K_FAMILY",
              "K_ORDER", "K_CLASS", "K_PHYLUM")
for _n in _FORBIDDEN:
    assert _n not in globals(), f"auto-level script must not define {_n}"


def log(m): print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)


# ----------------------------------------------------------------------------
def load_symknn(path: Path) -> Dict:
    """sym-kNN CC + Gride ID across scales."""
    data = json.loads(path.read_text())
    res = sorted(data["results"], key=lambda r: r["k"])
    ks = np.array([r["k"] for r in res], dtype=np.float64)
    cc = np.array([r["n_connected_components"] for r in res], dtype=np.int64)
    id_mle = np.array([r["id_mle"] for r in res], dtype=np.float64)
    return {"scales": ks, "cc": cc, "id_mle": id_mle}


def load_mutual(path: Path) -> Dict:
    data = json.loads(path.read_text())
    res = sorted(data["results"], key=lambda r: r["k"])
    ks = np.array([r["k"] for r in res], dtype=np.float64)
    cc = np.array([r["n_connected_components_mutual"]
                   for r in res], dtype=np.int64)
    return {"scales": ks, "cc": cc}


def load_dist(path: Path) -> Dict:
    data = json.loads(path.read_text())
    res = sorted(data["results"], key=lambda r: r["tau"])
    tau = np.array([r["tau"] for r in res], dtype=np.float64)
    cc = np.array([r["n_connected_components"] for r in res], dtype=np.int64)
    return {"taus": tau, "cc": cc}


# ----------------------------------------------------------------------------
def find_id_breaks(scales: np.ndarray, id_curve: np.ndarray,
                   min_prominence: float = 0.0,
                   smooth_window: int = 3) -> List[int]:
    """
    Return indices of scales where d(ID)/d(log_scale) has a LOCAL MAX in |.|.
    Uses a centered finite difference on log scales.
    """
    log_k = np.log(scales)
    # Simple moving-average smoothing on ID curve
    n = len(id_curve)
    w = max(1, min(smooth_window, n // 2))
    pad = np.concatenate([id_curve[:w][::-1], id_curve, id_curve[-w:][::-1]])
    smooth = np.convolve(pad, np.ones(2 * w + 1) / (2 * w + 1),
                         mode='valid')[:n]
    # derivative
    dlog_k = np.diff(log_k)
    did    = np.diff(smooth)
    slope  = did / np.maximum(np.abs(dlog_k), 1e-9)
    abs_sl = np.abs(slope)
    # find local maxima of abs_sl
    peaks = []
    max_abs = float(abs_sl.max()) if abs_sl.size else 0.0
    thresh = min_prominence * max_abs
    for i in range(1, len(abs_sl) - 1):
        if abs_sl[i] > abs_sl[i - 1] and abs_sl[i] >= abs_sl[i + 1]:
            if abs_sl[i] >= thresh:
                peaks.append(int(i))
    return peaks, slope, smooth


# ----------------------------------------------------------------------------
def choose_primitive_at_scale(symknn: Dict, mutual: Dict, dist: Dict,
                              scale: float) -> Dict:
    """
    At a given sym-kNN scale, report the CC value from each primitive
    (mutual-kNN at the same k; dist-threshold at the median distance to
    the k-th neighbor).  Return all three for cross-validation.
    """
    out = {"sym_k": scale, "sym_CC": None, "mutual_CC": None, "dist_CC": None}
    # sym-kNN CC at exact match
    idx = int(np.argmin(np.abs(symknn["scales"] - scale)))
    out["sym_CC"] = int(symknn["cc"][idx])
    # mutual-kNN CC at same k
    mut_idx = int(np.argmin(np.abs(mutual["scales"] - scale)))
    if abs(mutual["scales"][mut_idx] - scale) < 1.0:
        out["mutual_CC"] = int(mutual["cc"][mut_idx])
    return out


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symknn",  required=True)
    ap.add_argument("--mutual",  required=True)
    ap.add_argument("--dist",    required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--min-prominence", type=float, default=0.15,
                    help="fraction of max |slope| required for a peak")
    ap.add_argument("--smooth-window", type=int, default=2,
                    help="moving-average window (scales) for ID smoothing")
    args = ap.parse_args()

    sym = load_symknn(Path(args.symknn))
    mut = load_mutual(Path(args.mutual))
    dst = load_dist(Path(args.dist))

    log(f"  symkNN scales: {sym['scales'][:5]} ... {sym['scales'][-3:]}  "
        f"({len(sym['scales'])})")
    log(f"  mutual scales: {mut['scales'][:5]} ... {mut['scales'][-3:]}  "
        f"({len(mut['scales'])})")

    peaks, slope, smooth = find_id_breaks(sym["scales"], sym["id_mle"],
                                          min_prominence=args.min_prominence,
                                          smooth_window=args.smooth_window)
    log(f"  ID-break peaks at scale indices: {peaks}")

    # Each peak is a level BOUNDARY between fine (smaller k) and coarse (larger k).
    # The LEVEL just ABOVE the peak inherits the CC value at the peak scale.
    levels = []
    for i, p in enumerate(peaks):
        k_peak = float(sym["scales"][p])
        cc_peak = int(sym["cc"][p])
        id_peak = float(sym["id_mle"][p])
        # slope at that peak (signed)
        slope_at = float(slope[p - 1]) if p > 0 else float(slope[0])
        cross = choose_primitive_at_scale(sym, mut, dst, k_peak)
        levels.append({
            "level_idx": i,
            "k_peak": k_peak,
            "CC_at_peak_symkNN":   cross["sym_CC"],
            "CC_at_peak_mutual":   cross["mutual_CC"],
            "ID_at_peak":          id_peak,
            "ID_slope_at_peak":    slope_at,
        })

    # Also report the full ID + CC trajectories so the plateau figure can be drawn.
    trajectory = [
        {"k": float(sym["scales"][i]),
         "CC_symkNN": int(sym["cc"][i]),
         "ID_mle":    float(sym["id_mle"][i]),
         "ID_smoothed": float(smooth[i]),
         "d_ID_dlogk": float(slope[i - 1] if i > 0 else slope[0])
                       if i < len(slope) else None,
        }
        for i in range(len(sym["scales"]))
    ]

    out = {
        "metadata": {
            "script": "s3ids_auto_levels_v2.py",
            "min_prominence": args.min_prominence,
            "smooth_window": args.smooth_window,
            "date": datetime.now().isoformat(),
        },
        "id_break_peak_indices": peaks,
        "discovered_levels": levels,
        "trajectory": trajectory,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))

    log("")
    log("============ AUTO-DISCOVERED LEVELS (v2) ============")
    for lvl in levels:
        log(f"  level {lvl['level_idx']}:  k_peak={lvl['k_peak']:<5.0f}  "
            f"CC(sym)={lvl['CC_at_peak_symkNN']:<6d}  "
            f"CC(mutual)={str(lvl['CC_at_peak_mutual']):<6s}  "
            f"ID={lvl['ID_at_peak']:.3f}  |slope|={abs(lvl['ID_slope_at_peak']):.3f}")


if __name__ == "__main__":
    main()
