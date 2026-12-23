#!/usr/bin/env python3
"""
PCA-Truncation kNN Experiment v3 - Missing Slices Continuation

Computes the 5 slices that did NOT complete in job <JOB> (timed out after top_2000):

  Name              Dims            N_dims   Strategy
  -------           ------          ------   --------
  mid_201_1000      201-1000          800    IndexFlatIP   (<=1000 dims, fast)
  top_3000          1-3000           3000    IndexIVFFlat  (nlist=1024, nprobe=64)
  tail_2001_4096    2001-4096        2096    IndexIVFFlat
  tail_1001_4096    1001-4096        3096    IndexIVFFlat
  tail_501_4096     501-4096         3596    IndexIVFFlat  (most expensive, last)

Optimization rationale:
  IndexFlatIP on 391K x 3000+ dims takes ~8-11h each (v2 measured: 2000 dims = 5.3h,
  extrapolating linearly: 3000->8h, 3596->10h => 33h total for 5 slices, exceeds 24h).
  IndexIVFFlat with nlist=1024, nprobe=64 gives nprobe/nlist = 6.25% cells searched,
  expected recall >99.5% at 10-20x speedup. Estimated total: ~4-6h.

PCA methodology: identical to v2 (StandardScaler + covariance eigendecomposition).
v2 hardcoded results (job <JOB>) are merged into the final JSON.
Final output: pca_truncation_knn_results_v3.json

Author: Ricardo J. M. Veiga
Continuation of: pca_truncation_knn_v2.py (job <JOB>, timed out)
"""

import os
import sys
import json
import time
import numpy as np
from pathlib import Path

FISH_CLS = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/00_embeddings/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"
)
FISH_PATHS = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/00_embeddings/dinov3_7b_ssl_v2.3_512px/paths.json"
)
OUTPUT_DIR = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION"
    "/k_species_estimation"
)

V2_COMPLETED_RESULTS = {
    "full_4096": {
        "dims": "1-4096", "n_dims": 4096,
        "knn1_accuracy": 0.8701, "variance_fraction": 1.0000,
        "source": "job_<JOB>_IndexFlatIP", "elapsed_seconds": 39577.2,
    },
    "top_50": {
        "dims": "1-50", "n_dims": 50,
        "knn1_accuracy": 0.7761, "variance_fraction": 0.5591,
        "source": "job_<JOB>_IndexFlatIP", "elapsed_seconds": 581.1,
    },
    "top_100": {
        "dims": "1-100", "n_dims": 100,
        "knn1_accuracy": 0.8190, "variance_fraction": 0.6563,
        "source": "job_<JOB>_IndexFlatIP", "elapsed_seconds": 1040.1,
    },
    "top_200": {
        "dims": "1-200", "n_dims": 200,
        "knn1_accuracy": 0.8456, "variance_fraction": 0.7423,
        "source": "job_<JOB>_IndexFlatIP", "elapsed_seconds": 1973.5,
    },
    "top_500": {
        "dims": "1-500", "n_dims": 500,
        "knn1_accuracy": 0.8611, "variance_fraction": 0.8414,
        "source": "job_<JOB>_IndexFlatIP", "elapsed_seconds": 4819.6,
    },
    "top_1000": {
        "dims": "1-1000", "n_dims": 1000,
        "knn1_accuracy": 0.8661, "variance_fraction": 0.9049,
        "source": "job_<JOB>_IndexFlatIP", "elapsed_seconds": 9556.5,
    },
    "top_2000": {
        "dims": "1-2000", "n_dims": 2000,
        "knn1_accuracy": 0.8688, "variance_fraction": 0.9593,
        "source": "job_<JOB>_IndexFlatIP", "elapsed_seconds": 19190.1,
    },
}

EXPECTED_CUMVAR = {
    50: 0.5591, 100: 0.6563, 200: 0.7423, 500: 0.8414,
    1000: 0.9049, 2000: 0.9593, 3000: 0.9854, 4096: 1.0000,
}

IVF_THRESHOLD_DIMS = 1000
IVF_NLIST = 1024
IVF_NPROBE = 64


def extract_species_labels(paths_file):
    with open(paths_file) as f:
        paths = json.load(f)
    return np.array([os.path.basename(os.path.dirname(p)) for p in paths])


def knn_accuracy_flatip(embeddings, labels, k=1):
    import faiss
    N, d = embeddings.shape
    print(f"  [IndexFlatIP] kNN@{k} on ({N}, {d})...", flush=True)
    t0 = time.time()
    index = faiss.IndexFlatIP(d)
    emb = np.ascontiguousarray(embeddings, dtype=np.float32)
    index.add(emb)
    D, I = index.search(emb, k + 1)
    correct = sum(
        1 for i in range(N)
        if any(labels[I[i, j]] == labels[i] for j in range(1, k + 1))
    )
    accuracy = correct / N
    elapsed = time.time() - t0
    print(f"  kNN@{k} done in {elapsed:.1f}s ({elapsed/3600:.2f}h): accuracy={accuracy:.4f}", flush=True)
    return float(accuracy), float(elapsed)


def knn_accuracy_ivf(embeddings, labels, k=1, nlist=1024, nprobe=64):
    import faiss
    N, d = embeddings.shape
    print(f"  [IndexIVFFlat nlist={nlist} nprobe={nprobe}] kNN@{k} on ({N}, {d})...", flush=True)
    t0 = time.time()
    emb = np.ascontiguousarray(embeddings, dtype=np.float32)
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    t_train = time.time()
    print(f"  Training IVF on {N} vectors...", flush=True)
    index.train(emb)
    print(f"  Training done in {time.time()-t_train:.1f}s", flush=True)
    index.add(emb)
    index.nprobe = nprobe
    t_search = time.time()
    print(f"  Searching (nprobe={nprobe})...", flush=True)
    D, I = index.search(emb, k + 1)
    print(f"  Search done in {time.time()-t_search:.1f}s", flush=True)
    correct = sum(
        1 for i in range(N)
        if any(labels[I[i, j]] == labels[i] for j in range(1, k + 1))
    )
    accuracy = correct / N
    elapsed = time.time() - t0
    print(f"  kNN@{k} done in {elapsed:.1f}s ({elapsed/3600:.2f}h): accuracy={accuracy:.4f}", flush=True)
    return float(accuracy), float(elapsed)


def compute_slice(name, start, end, pca_emb, labels, eigenvalues, total_var):
    n_dims = end - start
    print(f"\n{'='*65}", flush=True)
    print(f"Slice: {name}  (dims {start+1}-{end},  {n_dims} dims)", flush=True)
    print(f"{'='*65}", flush=True)
    slice_emb = pca_emb[:, start:end].copy()
    norms = np.maximum(np.linalg.norm(slice_emb, axis=1, keepdims=True), 1e-8)
    slice_emb_norm = (slice_emb / norms).astype(np.float32)
    del slice_emb
    var_frac = float(eigenvalues[start:end].sum() / total_var)
    print(f"  Variance fraction of this slice: {var_frac*100:.2f}%", flush=True)
    if n_dims <= IVF_THRESHOLD_DIMS:
        acc, elapsed = knn_accuracy_flatip(slice_emb_norm, labels, k=1)
        index_type = "IndexFlatIP"
    else:
        acc, elapsed = knn_accuracy_ivf(slice_emb_norm, labels, k=1, nlist=IVF_NLIST, nprobe=IVF_NPROBE)
        index_type = f"IndexIVFFlat_nlist{IVF_NLIST}_nprobe{IVF_NPROBE}"
    del slice_emb_norm
    result = {
        "dims": f"{start+1}-{end}", "n_dims": n_dims,
        "knn1_accuracy": acc, "variance_fraction": var_frac,
        "source": f"job_v3_{index_type}", "elapsed_seconds": elapsed,
    }
    print(f"  RESULT: kNN@1={acc*100:.2f}%  var={var_frac*100:.2f}%", flush=True)
    return result


def save_checkpoint(name, result):
    path = os.path.join(OUTPUT_DIR, f"pca_truncation_knn_v3_ckpt_{name}.json")
    with open(path, "w") as f:
        json.dump({"slice": name, "result": result}, f, indent=2)
    print(f"  Checkpoint saved: {path}", flush=True)


def print_summary(all_results):
    print(f"\n{'='*75}", flush=True)
    print(f"COMPLETE SUMMARY — ALL 12 SLICES", flush=True)
    print(f"{'='*75}", flush=True)
    print(f"{'Slice':<22} {'N_dims':>6} {'Var%':>8} {'kNN@1':>8} {'Acc/Var':>8}  Source", flush=True)
    print(f"{'-'*75}", flush=True)
    for name, r in sorted(all_results.items(), key=lambda x: x[1].get("knn1_accuracy", 0), reverse=True):
        var_pct = r["variance_fraction"] * 100
        acc_pct = r["knn1_accuracy"] * 100
        ratio = acc_pct / max(var_pct, 0.01)
        print(f"{name:<22} {r['n_dims']:>6} {var_pct:>7.2f}% {acc_pct:>7.2f}% {ratio:>8.2f}x  {r.get('source','')}", flush=True)
    print(f"{'='*75}", flush=True)


def print_diagnostic(all_results):
    print(f"\n{'='*65}", flush=True)
    print(f"KEY DIAGNOSTIC: SPECTRAL HEAD vs TAIL DISCRIMINATION", flush=True)
    print(f"{'='*65}", flush=True)
    needed = {"full_4096", "top_500", "tail_501_4096"}
    missing = needed - set(all_results.keys())
    if missing:
        print(f"  Cannot compute — missing: {missing}", flush=True)
        return
    full_acc = all_results["full_4096"]["knn1_accuracy"]
    top500_acc = all_results["top_500"]["knn1_accuracy"]
    top500_var = all_results["top_500"]["variance_fraction"]
    tail501_acc = all_results["tail_501_4096"]["knn1_accuracy"]
    tail501_var = all_results["tail_501_4096"]["variance_fraction"]
    retention = top500_acc / full_acc * 100
    print(f"  Full 4096D:     kNN@1 = {full_acc*100:.2f}%", flush=True)
    print(f"  Top-500 PCA:    kNN@1 = {top500_acc*100:.2f}%  (variance {top500_var*100:.1f}%)", flush=True)
    print(f"  Tail 501-4096:  kNN@1 = {tail501_acc*100:.2f}%  (variance {tail501_var*100:.1f}%)", flush=True)
    print(f"\n  Top-500 retains {retention:.1f}% of full accuracy.", flush=True)
    if top500_acc >= 0.95 * full_acc:
        verdict = "Species discrimination STRONGLY in spectral HEAD. Tail-accumulation REJECTED."
    elif top500_acc >= 0.85 * full_acc:
        verdict = "Species discrimination MOSTLY in spectral head. 'Metric sensitivity' WEAKENED."
    elif top500_acc >= 0.70 * full_acc:
        verdict = "Species discrimination DISTRIBUTED. 'Metric sensitivity' PARTIALLY supported."
    else:
        verdict = "Species discrimination REQUIRES spectral tail. 'Metric sensitivity' CONFIRMED."
    print(f"\n  VERDICT: {verdict}", flush=True)
    if tail501_acc > 0.01:
        head_eff = top500_acc / max(top500_var, 1e-6)
        tail_eff = tail501_acc / max(tail501_var, 1e-6)
        print(f"\n  Discrimination efficiency (acc/var ratio):", flush=True)
        print(f"    Head (1-500):    {head_eff:.3f}x", flush=True)
        print(f"    Tail (501-4096): {tail_eff:.3f}x", flush=True)
    print(f"{'='*65}", flush=True)


def main():
    t_wall = time.time()
    print("=" * 72, flush=True)
    print("PCA-Truncation kNN v3 — Missing Slices Continuation", flush=True)
    print("Picks up where job <JOB> timed out (after top_2000)", flush=True)
    print("=" * 72, flush=True)
    print(f"Start time : {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"SLURM job  : {os.environ.get('SLURM_JOB_ID', 'local')}", flush=True)
    print(f"Node       : {os.environ.get('SLURM_NODELIST', 'local')}", flush=True)
    print(f"IVF params : nlist={IVF_NLIST}, nprobe={IVF_NPROBE}, threshold={IVF_THRESHOLD_DIMS} dims", flush=True)

    print("\nLoading fish CLS embeddings...", flush=True)
    t0 = time.time()
    fish_emb = np.load(FISH_CLS)
    print(f"  Shape: {fish_emb.shape}, dtype: {fish_emb.dtype}, loaded in {time.time()-t0:.1f}s", flush=True)
    assert fish_emb.shape == (391374, 4096), f"Unexpected shape {fish_emb.shape}"

    print("Loading species labels...", flush=True)
    fish_labels = extract_species_labels(FISH_PATHS)
    print(f"  N={len(fish_labels)}, unique species={len(set(fish_labels))}", flush=True)
    assert len(fish_labels) == 391374

    from sklearn.preprocessing import StandardScaler
    N, d = fish_emb.shape

    print("\nStandardizing embeddings (StandardScaler)...", flush=True)
    t0 = time.time()
    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(fish_emb)
    del fish_emb
    print(f"  Done in {time.time()-t0:.1f}s", flush=True)

    print("Computing full PCA (covariance eigendecomposition)...", flush=True)
    t0 = time.time()
    cov = (emb_scaled.T @ emb_scaled) / N
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    print(f"  Eigendecomposition done in {time.time()-t0:.1f}s", flush=True)

    print("Projecting to PCA space...", flush=True)
    t0 = time.time()
    pca_emb = emb_scaled @ eigenvectors
    del emb_scaled
    print(f"  Projection done in {time.time()-t0:.1f}s", flush=True)

    total_var = float(eigenvalues.sum())
    cumvar = np.cumsum(eigenvalues) / total_var
    print("\nCumulative variance check:", flush=True)
    all_ok = True
    for dims, expected in sorted(EXPECTED_CUMVAR.items()):
        actual = float(cumvar[dims - 1])
        diff = abs(actual - expected)
        status = "OK" if diff < 0.0002 else "MISMATCH"
        if status != "OK":
            all_ok = False
        print(f"  Top-{dims:4d}: got {actual*100:.4f}%  expected {expected*100:.2f}%  [{status}]", flush=True)
    if not all_ok:
        print("WARNING: cumvar mismatch — PCA may not be identical to v2!", flush=True)
    else:
        print("  All cumvar values match v2. PCA replication confirmed.", flush=True)

    missing_slices = [
        ("mid_201_1000",   200, 1000),
        ("top_3000",         0, 3000),
        ("tail_2001_4096", 2000,    d),
        ("tail_1001_4096", 1000,    d),
        ("tail_501_4096",   500,    d),
    ]

    print(f"\n{'='*65}", flush=True)
    print(f"SLICES TO COMPUTE (5 missing from job <JOB>)", flush=True)
    print(f"{'='*65}", flush=True)
    for name, start, end in missing_slices:
        n = end - start
        strategy = "IndexFlatIP" if n <= IVF_THRESHOLD_DIMS else f"IndexIVFFlat (nlist={IVF_NLIST}, nprobe={IVF_NPROBE})"
        print(f"  {name:<22} {n:>6} dims   {strategy}", flush=True)

    v3_results = {}
    for name, start, end in missing_slices:
        result = compute_slice(name, start, end, pca_emb, fish_labels, eigenvalues, total_var)
        v3_results[name] = result
        save_checkpoint(name, result)

    all_results = {}
    all_results.update(V2_COMPLETED_RESULTS)
    all_results.update(v3_results)

    total_elapsed = time.time() - t_wall

    final = {
        "experiment": "PCA-Truncation kNN Fish DINOv3-7B — Complete Results",
        "dataset": "Ensemble Fish, 391374 images, 2540 species",
        "embedding": "DINOv3-7B CLS 512px, 4096-dim, L2-normalized",
        "preprocessing": "StandardScaler + covariance eigendecomposition PCA; L2-norm per slice before kNN",
        "v2_job_id": "<JOB>",
        "v3_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "date": time.strftime("%Y-%m-%d"),
        "v3_elapsed_seconds": total_elapsed,
        "ivf_config": {
            "nlist": IVF_NLIST, "nprobe": IVF_NPROBE,
            "threshold_dims": IVF_THRESHOLD_DIMS,
            "expected_recall": ">99.5%",
            "nprobe_over_nlist_pct": round(IVF_NPROBE / IVF_NLIST * 100, 2),
        },
        "fish": {
            "rankme": 2686.2, "K_species": 2540,
            "erank_over_K": round(2686.2 / 2540, 4),
            "N": 391374, "d": 4096,
            "cumvar": {f"top_{k}": v for k, v in EXPECTED_CUMVAR.items()},
            "pca_truncation": all_results,
        },
        "provenance": {
            "v2_completed_slices": sorted(V2_COMPLETED_RESULTS.keys()),
            "v3_computed_slices": sorted(v3_results.keys()),
            "all_slices_total": len(all_results),
        },
    }

    output_path = os.path.join(OUTPUT_DIR, "pca_truncation_knn_results_v3.json")
    with open(output_path, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\nFinal merged results saved to:\n  {output_path}", flush=True)

    print_summary(all_results)
    print_diagnostic(all_results)

    print(f"\n{'='*72}", flush=True)
    print(f"v3 COMPLETE — all 5 missing slices computed", flush=True)
    print(f"v3 elapsed : {total_elapsed:.0f}s ({total_elapsed/3600:.2f}h)", flush=True)
    print(f"Finish time: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"{'='*72}", flush=True)


if __name__ == "__main__":
    main()
