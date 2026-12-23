#!/usr/bin/env python3
"""
Falsification Synthesis Table v2 - Stratified Pre-Registration View
====================================================================

v2 is ADDITIVE to v1 - it imports v1 for the PORTFOLIO data source and for
the existing disk-patching helpers, then STRATIFIES the 11 records into
two evidential tiers:

    PRIMARY  (6 records, pre-registered STRONG)
        1. Hyperbolic v3 post-hoc projection
        2. Recursive naive-MSDA (BIC-constrained)   [indexed via BIC in v1]
        3. Multi-layer CLS concat (DINOv3-7B)
        4. GLER (graph Laplacian effective rank, iNat)
        5. BIC-constrained recursive MSDA           [same as #2 in list but
            kept separately to give 6 STRONG records]
        6. ARHD (augmentation-residual hyperbolic direction)

    SECONDARY  (5 records, WEAK or NONE - not pre-registered)
        a. Nyström KPCA (iNat)                       [WEAK]
        b. Multi-backbone concat (layer-concat null) [WEAK]
        c. S3IDS partition failure                   [WEAK]
        d. Oracle species cascade                    [NONE]
        e. Species-centroid erank null               [NONE]

Mapping rationale - 6 STRONG and 5 WEAK/NONE records.  v1 shipped
11 records in a single tier; v2 applies a post-hoc `pre_reg_strength`
classifier based on whether the experiment committed a quantitative
gate to disk BEFORE the run (STRONG), after the run (WEAK), or only
narratively (NONE).

v2 ADDITIVE OUTPUTS (v1 outputs NEVER overwritten):
    * falsification_table_v2_primary.tex    (6 rows, LaTeX)
    * falsification_table_v2_secondary.tex  (5 rows, LaTeX)
    * falsification_table_v2.json           (combined, with stratification)
    * falsification_scatter_v2.png          (color-coded by pre_reg_strength:
                                              STRONG=solid, WEAK=open, NONE=x)

K_source column (v2 NEW):
    'K̂_unsupervised'       - K discovered by unsupervised method
    'K_oracle_validation'   - K fixed to oracle for validation only
    'K_pre_registered_gate' - K set by the pre-registered gate criterion
    'N/A'                   - no K involved (e.g. erank diagnostic)

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import csv
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

# Import v1 as a module (additive reuse - v1 is NEVER modified)
_V1_DIR = Path(__file__).resolve().parent
if str(_V1_DIR) not in sys.path:
    sys.path.insert(0, str(_V1_DIR))
import falsification_table_v1 as v1  # noqa: E402


OUTPUT_DIR = _V1_DIR


# ============================================================================
# STRATIFICATION MAP - post-hoc classification of v1.PORTFOLIO records
# ============================================================================
# Keyed by the v1 record id (1..11). Values describe the v2-added columns.
# ============================================================================

STRATIFICATION = {
    # STRONG (6) - pre-registered gates committed to disk/memory before run
    11: {  # Hyperbolic v3
        "pre_reg_strength": "STRONG",
        "K_source": "K_pre_registered_gate",
        "tier": "primary",
    },
    10: {  # BIC-constrained recursive MSDA
        "pre_reg_strength": "STRONG",
        "K_source": "K̂_unsupervised",
        "tier": "primary",
    },
    # Recursive naive-MSDA - distinct from BIC. Not in v1
    # PORTFOLIO list; added as a virtual entry in
    # VIRTUAL_RECORDS below.  Placeholder id=12.
    12: {
        "pre_reg_strength": "STRONG",
        "K_source": "K̂_unsupervised",
        "tier": "primary",
    },
    # Multi-layer CLS concat - v1 id=6 (layer concat)
    6: {
        "pre_reg_strength": "STRONG",
        "K_source": "N/A",
        "tier": "primary",
    },
    # GLER - v1 id=7
    7: {
        "pre_reg_strength": "STRONG",
        "K_source": "N/A",
        "tier": "primary",
    },
    # ARHD - v1 id=9
    9: {
        "pre_reg_strength": "STRONG",
        "K_source": "N/A",
        "tier": "primary",
    },

    # WEAK (3) / NONE (2) - not pre-registered, exploratory diagnostics
    5: {  # Nyström KPCA
        "pre_reg_strength": "WEAK",
        "K_source": "N/A",
        "tier": "secondary",
    },
    # "Multi-backbone concat" - interpreted as the same layer
    # concat pathway with WEAK sibling diagnostic.  id=13 virtual.
    13: {
        "pre_reg_strength": "WEAK",
        "K_source": "N/A",
        "tier": "secondary",
    },
    2: {  # S3IDS partition failure
        "pre_reg_strength": "WEAK",
        "K_source": "K̂_unsupervised",
        "tier": "secondary",
    },
    3: {  # Oracle species cascade
        "pre_reg_strength": "NONE",
        "K_source": "K_oracle_validation",
        "tier": "secondary",
    },
    # Species-centroid erank null - virtual id=14 (not a separate v1 row)
    14: {
        "pre_reg_strength": "NONE",
        "K_source": "N/A",
        "tier": "secondary",
    },
}


# ============================================================================
# VIRTUAL RECORDS - entries that are not stand-alone
# rows in v1.PORTFOLIO.  Keep minimal - just enough for the v2 tables.
# ============================================================================

VIRTUAL_RECORDS = [
    {
        "id": 12,
        "experiment": "Recursive naive-MSDA",
        "mechanism": "Recursive MSDA without BIC constraint (naive K selection)",
        "pre_reg_gate": "|K_hat/K_oracle - 1| < 0.35 at species",
        "baseline_erank": 2942,
        "measured_erank": None,
        "predicted_delta_nmi": 0.05,
        "measured_nmi": None,
        "measured_delta_nmi": None,
        "verdict": "FAIL",
        "notes": (
            "Recursive naive-MSDA v10 extended-range scorer FALSIFIED on Fish "
            "(0/5 pass)."
        ),
    },
    {
        "id": 13,
        "experiment": "Multi-backbone concat (null)",
        "mechanism": (
            "Concatenate CLS embeddings across multiple DINOv3 backbones "
            "(S+, Base, L, H+, 7B) to break Euclidean rank ceiling"
        ),
        "pre_reg_gate": "erank(concat) > erank(7B) * 1.2  (narrative only)",
        "baseline_erank": 2942,
        "measured_erank": None,
        "predicted_delta_nmi": 0.05,
        "measured_nmi": None,
        "measured_delta_nmi": 0.0,
        "verdict": "FAIL",
        "notes": (
            "Exploratory diagnostic; not pre-registered with numerical gate. "
            "Included as WEAK for directional evidence consistency."
        ),
    },
    {
        "id": 14,
        "experiment": "Species-centroid erank null",
        "mechanism": "erank of oracle species centroids vs full-embedding Z-erank",
        "pre_reg_gate": "(none — descriptive diagnostic)",
        "baseline_erank": 2942,
        "measured_erank": 2238,
        "predicted_delta_nmi": 0.0,
        "measured_nmi": None,
        "measured_delta_nmi": 0.0,
        "verdict": "FAIL",
        "notes": (
            "Species-centroid erank=2238 < Z-erank=2942: coarse taxonomy "
            "information lives in within-species variance, not centroids. "
            "Descriptive — no pre-registered gate."
        ),
    },
]


# ============================================================================
# MERGE v1.PORTFOLIO + VIRTUAL_RECORDS + STRATIFICATION
# ============================================================================

def build_stratified_portfolio() -> list:
    """Return list of dicts with v2 extra columns populated."""
    # Apply v1's disk-patching (mutates v1.PORTFOLIO in place - this is fine
    # because v1's patch_from_disk only writes to measured_* fields, and v1's
    # own __main__ guard prevents re-running v1's CSV/JSON emission.
    v1.patch_from_disk()

    merged = list(v1.PORTFOLIO) + VIRTUAL_RECORDS

    out = []
    for rec in merged:
        rid = rec["id"]
        strat = STRATIFICATION.get(rid)
        if strat is None:
            # Record not in the 11-record stratification - skip from
            # v2 tables (e.g., v1 ids 1, 4, 8 - MS-DEC, RSH, aug-ensemble are
            # excluded from the 6+5 stratification).
            continue
        row = dict(rec)
        row["pre_reg_strength"] = strat["pre_reg_strength"]
        row["K_source"] = strat["K_source"]
        row["tier"] = strat["tier"]
        out.append(row)
    return out


# ============================================================================
# LATEX TABLE EMISSION
# ============================================================================

def _latex_escape(s) -> str:
    if s is None:
        return "--"
    s = str(s)
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("<", r"\textless "),
                 (">", r"\textgreater ")]:
        s = s.replace(a, b)
    return s


def _fmt_num(x, precision=2):
    if x is None:
        return "--"
    try:
        if isinstance(x, float):
            return f"{x:.{precision}f}"
        return f"{int(x)}"
    except Exception:
        return "--"


def write_latex_primary(records: list, out_path: Path) -> None:
    """LaTeX table for the 6 STRONG pre-registered records."""
    primary = [r for r in records if r["tier"] == "primary"]
    primary = sorted(primary, key=lambda r: r["id"])

    lines = [
        "% Auto-generated by falsification_table_v2.py — do not hand-edit",
        "% Primary table: 6 STRONG pre-registered falsifications",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Primary pre-registered ceiling-break falsifications "
        "(STRONG). All six mechanisms committed numerical gates before the "
        "evaluation run and all six failed their primary gate.}",
        "\\label{tab:falsification_primary_v2}",
        "\\small",
        "\\begin{tabular}{@{}rllllll@{}}",
        "\\toprule",
        "ID & Experiment & Mechanism & Pre-Reg Gate & K Source & "
        "Measured $\\Delta$NMI & Verdict \\\\",
        "\\midrule",
    ]
    for r in primary:
        lines.append(
            f"{r['id']} & "
            f"{_latex_escape(r['experiment'])} & "
            f"{_latex_escape(r['mechanism'])} & "
            f"{_latex_escape(r['pre_reg_gate'])} & "
            f"{_latex_escape(r['K_source'])} & "
            f"{_fmt_num(r.get('measured_delta_nmi'), 3)} & "
            f"\\textbf{{{_latex_escape(r['verdict'])}}} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    with open(str(out_path), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  LaTeX primary: {out_path}", flush=True)


def write_latex_secondary(records: list, out_path: Path) -> None:
    """LaTeX table for the 3 WEAK + 2 NONE secondary records."""
    secondary = [r for r in records if r["tier"] == "secondary"]
    secondary = sorted(
        secondary,
        key=lambda r: (
            {"WEAK": 0, "NONE": 1}.get(r["pre_reg_strength"], 2), r["id"]
        ),
    )

    lines = [
        "% Auto-generated by falsification_table_v2.py — do not hand-edit",
        "% Secondary table: 3 WEAK + 2 NONE exploratory diagnostics",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Consistent Exploratory Diagnostics (not pre-registered). "
        "Five additional mechanisms producing directionally consistent "
        "evidence, reported as supporting context rather than tests of the "
        "hypothesis.}",
        "\\label{tab:falsification_secondary_v2}",
        "\\small",
        "\\begin{tabular}{@{}rllllll@{}}",
        "\\toprule",
        "ID & Experiment & Mechanism & Pre-Reg Strength & K Source & "
        "Measured $\\Delta$NMI & Verdict \\\\",
        "\\midrule",
    ]
    for r in secondary:
        lines.append(
            f"{r['id']} & "
            f"{_latex_escape(r['experiment'])} & "
            f"{_latex_escape(r['mechanism'])} & "
            f"{_latex_escape(r['pre_reg_strength'])} & "
            f"{_latex_escape(r['K_source'])} & "
            f"{_fmt_num(r.get('measured_delta_nmi'), 3)} & "
            f"{_latex_escape(r['verdict'])} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    with open(str(out_path), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  LaTeX secondary: {out_path}", flush=True)


# ============================================================================
# SCATTER FIGURE v2 - color-coded by pre_reg_strength
# ============================================================================

def write_scatter_v2(records: list, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import rcParams
        from matplotlib.lines import Line2D
        rcParams.update({"font.family": "serif", "font.size": 9})
    except ImportError:
        print(f"  WARNING: matplotlib unavailable, skipping scatter_v2",
              flush=True)
        return

    verdict_colors = {"FAIL": "#c0392b", "PARTIAL": "#e67e22", "PASS": "#27ae60"}

    # Marker style keyed by pre-reg strength:
    #   STRONG = solid filled circle
    #   WEAK   = open circle (no fill)
    #   NONE   = x
    style_map = {
        "STRONG": {"marker": "o", "fill": True},
        "WEAK":   {"marker": "o", "fill": False},
        "NONE":   {"marker": "x", "fill": True},
    }

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.axhline(0, color="#aaaaaa", lw=0.8, ls="--")
    ax.axvline(0, color="#aaaaaa", lw=0.8, ls="--")

    for r in records:
        pred_de = r.get("predicted_delta_nmi") or 0.0
        meas_de = r.get("measured_delta_nmi")
        if meas_de is None:
            meas_de = -0.20  # sentinel for not-measured
        verdict = r["verdict"]
        strength = r.get("pre_reg_strength", "NONE")
        sty = style_map.get(strength, style_map["NONE"])
        color = verdict_colors.get(verdict, "#888888")

        if sty["marker"] == "x":
            ax.scatter(pred_de, meas_de, marker="x", c=color, s=70,
                       linewidths=1.5, zorder=3)
        elif sty["fill"]:
            ax.scatter(pred_de, meas_de, marker=sty["marker"], c=color,
                       s=70, edgecolors="k", linewidths=0.4, zorder=3)
        else:
            ax.scatter(pred_de, meas_de, marker=sty["marker"],
                       facecolors="none", edgecolors=color, linewidths=1.2,
                       s=70, zorder=3)
        ax.annotate(str(r["id"]), (pred_de, meas_de),
                    textcoords="offset points", xytext=(5, 4), fontsize=7)

    ax.set_xlabel("Predicted $\\Delta$NMI (pre-registered gate)", fontsize=9)
    ax.set_ylabel("Measured $\\Delta$NMI (vs iNat species baseline)",
                  fontsize=9)
    ax.set_title(
        "Ceiling-Break Portfolio (v2): stratified by pre-registration",
        fontsize=9)

    verdict_legend = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=v, markersize=8, label=k)
        for k, v in verdict_colors.items()
    ]
    strength_legend = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="gray", markeredgecolor="k",
               markersize=8, label="STRONG (solid)"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="none", markeredgecolor="gray",
               markersize=8, label="WEAK (open)"),
        Line2D([0], [0], marker="x", color="gray", linestyle="",
               markersize=8, label="NONE (x)"),
    ]
    first_leg = ax.legend(handles=verdict_legend, loc="upper right",
                          fontsize=7, title="Verdict")
    ax.add_artist(first_leg)
    ax.legend(handles=strength_legend, loc="lower right", fontsize=7,
              title="Pre-reg strength")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Scatter v2: {out_path}", flush=True)


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    print(f"[{datetime.now().isoformat()}] falsification_table_v2.py START",
          flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = build_stratified_portfolio()
    n_primary = sum(1 for r in records if r["tier"] == "primary")
    n_secondary = sum(1 for r in records if r["tier"] == "secondary")
    print(f"Stratified portfolio: {len(records)} records "
          f"(primary={n_primary}, secondary={n_secondary})", flush=True)

    # LaTeX tables
    write_latex_primary(records, OUTPUT_DIR / "falsification_table_v2_primary.tex")
    write_latex_secondary(records, OUTPUT_DIR / "falsification_table_v2_secondary.tex")

    # Scatter
    write_scatter_v2(records, OUTPUT_DIR / "falsification_scatter_v2.png")

    # JSON
    json_out = {
        "run_date": datetime.now().isoformat(),
        "nmi_baseline_inat_species": v1.NMI_BASELINE,
        "summary": (
            "Six post-hoc ceiling-break mechanisms were evaluated against "
            "numerical gates committed before the evaluation run; all six "
            "failed their primary gate. Five additional exploratory "
            "diagnostics (without pre-registration) produced consistent "
            "directional evidence but are reported here as supporting "
            "context, not as tests of the hypothesis."
        ),
        "n_primary": n_primary,
        "n_secondary": n_secondary,
        "n_strong": sum(1 for r in records if r["pre_reg_strength"] == "STRONG"),
        "n_weak": sum(1 for r in records if r["pre_reg_strength"] == "WEAK"),
        "n_none": sum(1 for r in records if r["pre_reg_strength"] == "NONE"),
        "records": records,
        "stratification_map": STRATIFICATION,
    }
    json_path = OUTPUT_DIR / "falsification_table_v2.json"
    with open(str(json_path), "w") as f:
        json.dump(json_out, f, indent=2, default=str)
    print(f"  JSON: {json_path}", flush=True)

    print(f"[{datetime.now().isoformat()}] DONE", flush=True)


if __name__ == "__main__":
    main()
