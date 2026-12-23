#!/usr/bin/env python3
"""Recompute the values of the main tables and of Fig. 3 from the result files in this repository.

One sub-command per item of the main text (the Makefile at the repository root calls them):

    python scripts/reproduce.py tab1     dataset statistics, from the per-image label arrays
    python scripts/reproduce.py tab2     MSDA-UPGMA at oracle K: 5-seed mean and std, from the seed files
    python scripts/reproduce.py tab3     MSDA-UPGMA row: 25-seed medians of the discovered counts
    python scripts/reproduce.py tab4     MSDA-UPGMA row: Dasgupta cost and dendrogram purity, 5 seeds
    python scripts/reproduce.py tab5     DINOv3-Large (PCA-768), BioCLIP-2 and DINOv3-7B, 5 seeds
    python scripts/reproduce.py fig3     backbone-scaling figure, drawn by the shipped figure script

Every sub-command reads only files shipped here; none needs the embeddings. The step from
the embeddings to these files is listed, script by script, in `reproduction_manifest.json`.
Rows of the tables whose result files are not in this repository are named in that file.

Written for this repository. Needs numpy; `fig3` also needs matplotlib.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("order", "family", "genus", "species")
SEEDS = (42, 123, 456, 789, 2024)

V10_DIR = ROOT / "scripts" / "python" / "v10_results"
MSDA_JSON = ROOT / "results" / "source_runs" / "msda_results" / "msda_v10_data_driven.json"
BATTERY_JSON = ROOT / "scripts" / "python" / "hierarchy_battery_msda_k_v1_results.json"
LARGE_JSON = ROOT / "results" / "source_runs" / "dinov3_large_results" / "dinov3_large_pca768_oc_upgma_v1.json"
BIOCLIP2_JSON = ROOT / "results" / "source_runs" / "bioclip2_results" / "bioclip2_oc_upgma_evaluation_v1.json"
SCALING_CSV = (ROOT / "scripts" / "metrics" / "results" / "parameter_matched_comparison"
               / "parameter_matched_comparison_summary_v2.csv")
FIG3_SCRIPT = ROOT / "scripts" / "figures" / "generate_fig_backbone_scaling_v5.py"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(values, ddof: int = 0) -> tuple[float, float]:
    """Mean and standard deviation over the seeds.

    Tab. 2 and Tab. 5 use the numpy default (n in the denominator, ddof = 0); the run behind
    Tab. 4 summarised its seeds with n - 1 (ddof = 1). Each sub-command follows its table.
    """
    a = np.asarray(values, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=ddof))


def oracle_k_seed_values(k_micro: int = 5000) -> dict:
    """NMI and ARI of the oracle-K cuts, per level and per seed, from the seed files."""
    out = {lv: {"nmi": [], "ari": []} for lv in LEVELS}
    for seed in SEEDS:
        ev = load(V10_DIR / f"v10_7b_cls_average_K{k_micro}_seed{seed}.json")["oracle_evaluation"]
        for lv in LEVELS:
            out[lv]["nmi"].append(ev[lv]["nmi"])
            out[lv]["ari"].append(ev[lv]["ari"])
    return out


def tab1(_args) -> None:
    sys.path.insert(0, str(ROOT / "scripts" / "labels_and_tables"))
    import dataset_statistics_table

    sys.argv = [sys.argv[0]]
    dataset_statistics_table.main()


def tab2(_args) -> None:
    vals = oracle_k_seed_values()
    print("MSDA-UPGMA at oracle K, DINOv3-7B [CLS], K_micro = 5,000, seeds " + ", ".join(map(str, SEEDS)))
    print(f"{'Level':<9}{'NMI mean':>10}{'NMI std':>9}{'ARI mean':>10}{'ARI std':>9}   per-seed NMI")
    for lv in LEVELS:
        nm, ns = mean_std(vals[lv]["nmi"])
        am, as_ = mean_std(vals[lv]["ari"])
        seeds = " ".join(f"{v:.4f}" for v in vals[lv]["nmi"])
        print(f"{lv:<9}{nm:>10.3f}{ns:>9.3f}{am:>10.3f}{as_:>9.3f}   {seeds}")


def tab3(_args) -> None:
    d = load(MSDA_JSON)
    oracle = d["oracle_K"]
    runs = d["v10_results"]["results"]
    print(f"MSDA, {len(runs)} staircases; discovered count per level")
    print(f"{'Level':<9}{'oracle K':>9}{'median K':>10}{'error of median %':>19}{'median |error| %':>18}{'min':>7}{'max':>7}")
    for lv in LEVELS:
        ks = [r["discovered"][lv] for r in runs]
        med = statistics.median(ks)
        err_of_median = 100.0 * (med - oracle[lv]) / oracle[lv]
        abs_errs = [100.0 * abs(k - oracle[lv]) / oracle[lv] for k in ks]
        print(f"{lv:<9}{oracle[lv]:>9}{med:>10.1f}{err_of_median:>+19.1f}{statistics.median(abs_errs):>18.1f}"
              f"{min(ks):>7}{max(ks):>7}")
    levels = sorted({r["L_star"] for r in runs})
    print(f"levels found by the elbow rule (L*), over the runs: {levels}")
    print("The species count is the effective rank of the embeddings in every run (set, not searched).")


def tab4(_args) -> None:
    d = load(BATTERY_JSON)
    per_seed = d["per_seed"]
    key = next(iter(next(iter(per_seed.values()))))
    print(f"{key}; cut counts used by the run: {d['MSDA_K']}; seeds {d['seeds']}")
    print(f"{'Measure':<36}{'mean':>8}{'std':>8}   per seed")
    for label, field in (("Dasgupta cost (normalised)", "Dasgupta_norm"),
                         ("Dendrogram purity (pair-weighted)", "DP_pair_weighted"),
                         ("Dendrogram purity (uniform)", "DP_uniform")):
        v = [per_seed[str(s)][key][field] for s in d["seeds"]]
        m, s = mean_std(v, ddof=1)
        print(f"{label:<36}{m:>8.3f}{s:>8.3f}   " + " ".join(f"{x:.4f}" for x in v))
    print("The INP and CPCC columns of the table come from runs whose files are not in this repository.")


def tab5(_args) -> None:
    large, bio = load(LARGE_JSON), load(BIOCLIP2_JSON)
    big = oracle_k_seed_values()
    print("Oracle-K cuts, K_micro = 5,000, 5 seeds; NMI mean (std) and ARI mean (std)")
    print(f"{'Level':<9}{'BioCLIP-2':>29}{'DINOv3-Large PCA-768':>31}{'DINOv3-7B':>31}{'dNMI (a)':>10}{'dNMI (b)':>10}")
    for lv in LEVELS:
        def cell(nmi, ari):
            (nm, ns), (am, as_) = mean_std(nmi), mean_std(ari)
            return nm, f"{nm:.3f} ({ns:.3f}) {am:.3f} ({as_:.3f})"

        def from_runs(doc):
            rows = doc["per_seed_results"]
            return cell([r["metrics"][lv]["NMI"] for r in rows], [r["metrics"][lv]["ARI"] for r in rows])

        b_nmi, b_txt = from_runs(bio)
        l_nmi, l_txt = from_runs(large)
        g_nmi, g_txt = cell(big[lv]["nmi"], big[lv]["ari"])
        print(f"{lv:<9}{b_txt:>29}{l_txt:>31}{g_txt:>31}{l_nmi - b_nmi:>+10.3f}{g_nmi - b_nmi:>+10.3f}")


def fig3(args) -> None:
    """Run the shipped figure script with its two path constants pointed at this repository."""
    src = FIG3_SCRIPT.read_text(encoding="utf-8")
    out_base = Path(args.out).resolve()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    start, end = src.index("CSV_PATH = ("), src.index("records = {}")
    header = f"CSV_PATH = {str(SCALING_CSV)!r}\nOUTPUT_BASE = {str(out_base)!r}\n\n"
    exec(compile(src[:start] + header + src[end:], str(FIG3_SCRIPT), "exec"), {"__name__": "__main__"})
    print(f"figure written with the base name {out_base}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="item", required=True)
    for name, fn in (("tab1", tab1), ("tab2", tab2), ("tab3", tab3), ("tab4", tab4), ("tab5", tab5)):
        sub.add_parser(name).set_defaults(fn=fn)
    p = sub.add_parser("fig3")
    p.add_argument("--out", default=str(ROOT / "build" / "fig_backbone_scaling"),
                   help="output base name, without extension")
    p.set_defaults(fn=fig3)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
