#!/usr/bin/env python3
"""
Canonical RankMe audit - compares the effective-rank formula variants used across the project.

Computes effective rank under FOUR variants for the Fish CLS embeddings:

    Variant A: linear σ, NO centering           ← canonical RankMe (Garrido 2023)
    Variant B: linear σ, WITH centering          ← manuscript (hadak_v10_3)
    Variant C: σ²,      NO centering             ← Roy & Vetterli 2007 spectral entropy
    Variant D: σ²,      WITH centering           ← SpecRC / Nyström v1 baseline

All four applied to the SAME 50K subsample (seed=42), so differences are
purely due to the formula, not sampling. L2-normalization is applied before
any SVD (matches manuscript pipeline).

Author: R. J. M. Veiga
"""
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

OUTPUT_DIR = Path("<CRESCO8_ROOT>/PFS/ltmp/"
                  "C5_EVALUATION/00_embeddings/erank_experiments")
OUTPUT_JSON = OUTPUT_DIR / "erank_canonical_rankme_audit_v1.json"

FISH_CLS = ("<CRESCO8_ROOT>/PFS/ltmp/"
            "C5_EVALUATION/00_embeddings/"
            "dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy")

SUBSAMPLE_N = 50_000
SEED = 42


def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return X / norms


def entropy_exp(p: np.ndarray) -> float:
    p = np.clip(p, 1e-30, 1.0)
    H = -np.sum(p * np.log(p))
    return float(np.exp(H))


def compute_all_variants(S: np.ndarray, S_centered: np.ndarray) -> dict:
    """S and S_centered are singular values of the uncentered and centered matrix."""
    # Variant A: linear σ, no centering  (canonical Garrido RankMe)
    pA = np.maximum(S, 1e-15) / np.maximum(S, 1e-15).sum()
    erank_A = entropy_exp(pA)

    # Variant B: linear σ, with centering  (manuscript hadak_v10_3)
    pB = np.maximum(S_centered, 1e-15) / np.maximum(S_centered, 1e-15).sum()
    erank_B = entropy_exp(pB)

    # Variant C: σ², no centering  (Roy & Vetterli 2007)
    S2 = S ** 2
    pC = S2 / S2.sum()
    erank_C = entropy_exp(pC)

    # Variant D: σ², with centering  (SpecRC/Nyström baseline)
    S2c = S_centered ** 2
    pD = S2c / S2c.sum()
    erank_D = entropy_exp(pD)

    return {
        "A_linear_no_center": erank_A,
        "B_linear_centered":  erank_B,
        "C_squared_no_center": erank_C,
        "D_squared_centered":  erank_D,
    }


def audit_dataset(name: str, cls_path: str, n_sub: int, seed: int) -> dict:
    log(f"--- {name.upper()} ---")
    log(f"Loading {cls_path}")
    X = np.load(cls_path, mmap_mode="r")
    n_total, d = X.shape
    log(f"  shape = {X.shape}")

    rng = np.random.RandomState(seed)
    if n_total > n_sub:
        idx = rng.choice(n_total, n_sub, replace=False)
        idx.sort()
        X_sub = np.asarray(X[idx], dtype=np.float64)
    else:
        X_sub = np.asarray(X, dtype=np.float64)
    log(f"  subsample: {X_sub.shape[0]} × {X_sub.shape[1]} (seed={seed})")

    # L2 normalize (matches manuscript pipeline)
    t0 = time.time()
    X_sub = l2_normalize(X_sub)
    log(f"  L2-normalized in {time.time()-t0:.1f}s")

    # SVD on UN-centered matrix
    t0 = time.time()
    _, S, _ = np.linalg.svd(X_sub, full_matrices=False)
    log(f"  SVD (uncentered) in {time.time()-t0:.1f}s "
        f"→ {len(S)} singular values, σ_max={S[0]:.3f}")

    # SVD on CENTERED matrix
    t0 = time.time()
    X_c = X_sub - X_sub.mean(axis=0, keepdims=True)
    _, S_c, _ = np.linalg.svd(X_c, full_matrices=False)
    log(f"  SVD (centered)  in {time.time()-t0:.1f}s "
        f"→ {len(S_c)} singular values, σ_max={S_c[0]:.3f}")

    variants = compute_all_variants(S, S_c)
    for k, v in variants.items():
        log(f"    erank [{k}] = {v:.2f}")

    return {
        "dataset": name,
        "cls_path": cls_path,
        "n_total": int(n_total),
        "n_samples": int(X_sub.shape[0]),
        "d_input": int(d),
        "seed": int(seed),
        "sigma_max_uncentered": float(S[0]),
        "sigma_max_centered":   float(S_c[0]),
        "erank": variants,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Output → {OUTPUT_JSON}")
    log(f"Subsample = {SUBSAMPLE_N}, seed = {SEED}")
    log(f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS','?')}")
    log(f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS','?')}")

    t_all = time.time()

    fish = audit_dataset("fish", FISH_CLS, SUBSAMPLE_N, SEED)

    # Reference values in the paper and code
    reference_values = {
        "fish": {
            "manuscript_erank_2646": {
                "formula": "B_linear_centered",
                "source": "hadak_v10_3_pure_score_staircase.py → compute_rankme()",
                "context": "RANKME_SPECIES constant in msda_v10_data_driven.py",
            },
            "twonn_baseline_320.97": {
                "formula": "D_squared_centered",
                "source": "compute_erank() of an earlier script (not included)",
            },
            "specrc_sanity_318.4": {
                "formula": "D_squared_centered",
                "source": "SpecRC validation step 1",
            },
        },
    }

    out = {
        "metadata": {
            "script": "erank_canonical_rankme_audit_v1.py",
            "date": datetime.now().isoformat(),
            "purpose": ("Report ALL four erank formula variants under "
                        "identical (L2-normalized, 50K seed=42) conditions."),
            "formula_definitions": {
                "A_linear_no_center":  "erank(Z) = exp(H(p)), p_i=σ_i/Σσ_j, no centering  [canonical RankMe, Garrido 2023]",
                "B_linear_centered":   "erank(Z) = exp(H(p)), p_i=σ_i/Σσ_j, centered before SVD  [main text]",
                "C_squared_no_center": "erank(Z) = exp(H(q)), q_i=σ_i²/Σσ_j², no centering  [Roy & Vetterli 2007]",
                "D_squared_centered":  "erank(Z) = exp(H(q)), q_i=σ_i²/Σσ_j², centered before SVD  [SpecRC / Nyström v1 baseline]",
            },
            "subsample_n": SUBSAMPLE_N,
            "seed": SEED,
            "l2_normalized_before_svd": True,
            "total_time_s": round(time.time() - t_all, 1),
            "references": [
                "Garrido, Assran, Ballas, Bardes, Najman, LeCun (2023). RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank. ICML.",
                "Roy, Vetterli (2007). The effective rank: a measure of effective dimensionality. EUSIPCO.",
            ],
        },
        "fish": fish,
        "reference_values_resolved": reference_values,
    }

    with OUTPUT_JSON.open("w") as f:
        json.dump(out, f, indent=2)
    log(f"DONE → {OUTPUT_JSON}")
    log(f"Total time: {time.time()-t_all:.1f}s")

    log("")
    log("===== SUMMARY =====")
    for ds, r in [("fish", fish)]:
        log(f"{ds:4s}  N={r['n_samples']}  d={r['d_input']}")
        for k, v in r["erank"].items():
            log(f"   {k:<22s} = {v:>9.2f}")


if __name__ == "__main__":
    main()
