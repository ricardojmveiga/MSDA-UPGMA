#!/usr/bin/env python3
"""
run_pipeline_portable.py - portable, infrastructure-agnostic entry point (demo + template).

Demonstrates the opt-in pattern for the additive reuse layer: auto-detect the compute
device (XPU/CUDA/CPU) via device_utils and resolve data via bundle_paths, then run the
OC-UPGMA cut (cosine distance + average/UPGMA linkage) exactly as Algorithm 2 specifies.

Runs out-of-the-box on a tiny synthetic example (no data needed), so the device + UPGMA
path is exercised on any infrastructure:

    python3 run_pipeline_portable.py                 # synthetic demo (auto device)
    python3 run_pipeline_portable.py --device cpu    # force a device

To run on real embeddings, set $MSDA_DATA_ROOT (see bundle_paths) and extend the loader;
heavy inputs (DINOv3 embeddings) are on Zenodo (see README.md).

The frozen as-ran scripts (for example scripts/python/*oc_upgma*.py) remain
the provenance record; this file neither replaces nor modifies them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # bundle co-location idiom
import device_utils  # noqa: E402


def oc_upgma_cut(centroids, K):
    """Algorithm 2 (OC-UPGMA): cosine distance + average (UPGMA) linkage, cut at K."""
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    Z = linkage(pdist(np.asarray(centroids, dtype=float), metric="cosine"), method="average")
    return fcluster(Z, t=K, criterion="maxclust")


def _synthetic(n_groups=4, per=15, dim=32, seed=42):
    import numpy as np
    rng = np.random.RandomState(seed)
    mus = rng.normal(0, 1, (n_groups, dim))
    X = np.vstack([rng.normal(mus[g], 0.05, (per, dim)) for g in range(n_groups)])
    y = np.repeat(range(n_groups), per)
    return X, y, n_groups


def main(argv=None):
    ap = argparse.ArgumentParser(description="Portable MSDA OC-UPGMA demo / template")
    ap.add_argument("--device", default=None, help="force device (cpu/cuda/xpu); default: auto-detect")
    ap.add_argument("--K", type=int, default=None, help="number of clusters to cut at")
    args = ap.parse_args(argv)

    try:
        import torch  # noqa: F401
        dev = device_utils.get_device(prefer=args.device)
        print("device:", device_utils.device_report(dev))
    except Exception as exc:  # torch absent → still run the CPU/numpy demo
        print(f"[info] torch unavailable ({exc!r}); running CPU/numpy demo")

    # config-driven parameters (no hardcoding); degrades gracefully if PyYAML/config absent
    try:
        import msda_config
        exp = msda_config.experiment()
        ds_name = exp["default_dataset"]
        ds = exp["datasets"][ds_name]
        prof = msda_config.profile()
        print(f"profile: {prof['name']} | dataset: {ds_name} | levels: {ds['levels']} "
              f"| oracle_K={ds['oracle_K']} | n_sigma={exp['msda']['n_sigma']} "
              f"| linkage={exp['msda']['linkage']}")
    except Exception as exc:
        print(f"[info] config not loaded ({exc!r}); using built-in demo defaults")

    try:
        X, y, g = _synthetic()
        K = args.K or g
        labels = oc_upgma_cut(X, K)
    except ImportError as exc:
        print(f"[info] the OC-UPGMA demo needs numpy + scipy (+ sklearn for ARI): {exc}. "
              f"Install them or run under the project env (e.g. conda gradientai). "
              f"The device/path layer above is independent of this.")
        return 0
    try:
        from sklearn.metrics import adjusted_rand_score
        print(f"OC-UPGMA synthetic demo: K={K}, ARI={adjusted_rand_score(y, labels):.3f} (expect ~1.0)")
    except ImportError:
        print(f"OC-UPGMA synthetic demo: K={K}, n_clusters={len(set(labels))} (sklearn absent; ARI skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())