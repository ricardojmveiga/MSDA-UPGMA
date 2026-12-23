#!/usr/bin/env python3
"""
Generate comparison tables from v2 metrics results.

Loads all JSON files from results/metrics_v2/, categorizes 27 methods,
and generates:
  1. CSV summary files (one per taxonomic level)
  2. LaTeX table files for the paper
  3. Summary statistics printed to stdout

V2 includes BCubed, ELM, V-Measure, TCQ, INP, FCR, Homogeneity
and Completeness.

Author: Ricardo J. M. Veiga
"""

import json
import glob
import os
import math
import csv
from collections import defaultdict

# ============================================================================
# Configuration
# ============================================================================
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results", "metrics_v2")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "tables_v2")

# Taxonomic levels and their oracle K values
LEVELS = {
    "species":    {"K_true": 2540, "label": "Species", "K_label": "2{,}540"},
    "genus":      {"K_true": 982,  "label": "Genus",   "K_label": "982"},
    "family":     {"K_true": 252,  "label": "Family",  "K_label": "252"},
    "order":      {"K_true": 68,   "label": "Order (Betancur-R)", "K_label": "68"},
    "order_ecof": {"K_true": 62,   "label": "Order (ECoF)",       "K_label": "62"},
}

# Method categorization
# Group 1: Supervised / Semi-Supervised (use labels or taxonomic text during training)
# Group 2: Oracle-K Clustering (self-supervised, use ground-truth K)
# Group 3: Deep Clustering (self-supervised, oracle K or near-oracle)
# Group 4: Auto-K Methods (discover K automatically)

METHOD_INFO = {
    # --- Supervised / Semi-Supervised ---
    "BioCLIP":              {"type": "Supervised",   "group": 1, "cite": "stevens2024bioclip",       "display": "BioCLIP"},
    "BioCLIP2":             {"type": "Supervised",   "group": 1, "cite": "stevens2025bioclip2",      "display": "BioCLIP~2"},
    "LabelPropagation":     {"type": "Semi-Sup.",    "group": 1, "cite": "zhu2002labelprop",         "display": "Label Propagation"},
    "PrototypicalNetworks": {"type": "Few-Shot",     "group": 1, "cite": "snell2017prototypical",    "display": "Prototypical Nets"},

    # --- Classical Clustering (Oracle K) ---
    "MiniBatchKMeans":      {"type": "Oracle-K",     "group": 2, "cite": "sculley2010web",           "display": "MiniBatch K-Means"},
    "Agglomerative":        {"type": "Oracle-K",     "group": 2, "cite": "murtagh2012algorithms",    "display": "Agglomerative"},
    "SpectralClustering":   {"type": "Oracle-K",     "group": 2, "cite": "von2007tutorial",          "display": "Spectral"},
    "CompleteLinkage":      {"type": "Oracle-K",     "group": 2, "cite": "defays1977efficient",      "display": "Complete Linkage"},
    "C5AutoHier_Oracle":    {"type": "Oracle-K",     "group": 2, "cite": "",                         "display": "C5-AutoHier (Oracle)"},

    # --- Deep Clustering (Oracle K or self-supervised pipeline) ---
    "ContrastiveClustering":{"type": "Deep-SS",      "group": 3, "cite": "li2021contrastive",        "display": "CC"},
    "SCAN":                 {"type": "Deep-SS",      "group": 3, "cite": "vangansbeke2020scan",      "display": "SCAN"},
    "DeepCluster":          {"type": "Deep-SS",      "group": 3, "cite": "caron2018deep",            "display": "DeepCluster"},
    "TURTLE":               {"type": "Deep-SS",      "group": 3, "cite": "kim2023turtle",            "display": "TURTLE"},
    "SwAV":                 {"type": "Deep-SS",      "group": 3, "cite": "caron2020swav",            "display": "SwAV"},
    "CPP":                  {"type": "Deep-SS",      "group": 3, "cite": "chu2022cpp",               "display": "CPP"},
    "L2H":                  {"type": "Deep-SS",      "group": 3, "cite": "gu2022l2h",                "display": "L2H"},

    # --- Auto-K Methods ---
    "FINCH":                {"type": "Auto-K",       "group": 4, "cite": "sarfraz2019finch",         "display": "FINCH"},
    "HDBSCAN":              {"type": "Auto-K",       "group": 4, "cite": "mcinnes2017hdbscan",       "display": "HDBSCAN"},
    "Louvain":              {"type": "Auto-K",       "group": 4, "cite": "blondel2008louvain",       "display": "Louvain"},
    "Leiden":               {"type": "Auto-K",       "group": 4, "cite": "traag2019leiden",          "display": "Leiden"},
    "DPGMM":                {"type": "Auto-K",       "group": 4, "cite": "blei2006variational",      "display": "DPGMM"},
    "DeepDPM":              {"type": "Auto-K",       "group": 4, "cite": "ronen2022deepdpm",         "display": "DeepDPM"},
    "XMeans":               {"type": "Auto-K",       "group": 4, "cite": "pelleg2000xmeans",         "display": "X-Means"},
    "BIRCH":                {"type": "Auto-K",       "group": 4, "cite": "zhang1996birch",           "display": "BIRCH"},
    "DECS":                 {"type": "Auto-K",       "group": 4, "cite": "liu2022decs",              "display": "DECS"},
    "TEMI":                 {"type": "Auto-K",       "group": 4, "cite": "do2023temi",               "display": "TEMI"},
    "DTN":                  {"type": "Auto-K",       "group": 4, "cite": "monnier2020dtn",           "display": "DTN"},
    "ICCE":                 {"type": "Auto-K",       "group": 4, "cite": "peng2022icce",             "display": "ICCE"},
    "C5AutoHier":           {"type": "Auto-K",       "group": 4, "cite": "",                         "display": "\\textbf{C5-AutoHier}"},
}

# Metrics of the per-level tables - match the format of Tab. S2 to S5
# Format: (json_key, display_name, higher_is_better, format_spec)
TABLE_METRICS = [
    ("BCubed_F1",        "B$^3$",   True,  ".3f"),
    ("ELM_F1",           "ELM",     True,  ".3f"),
    ("NMI",              "NMI",     True,  ".3f"),
    ("ARI",              "ARI",     True,  ".3f"),
    ("FMI",              "FMI",     True,  ".3f"),
    ("TCQ",              "TCQ",     True,  ".3f"),
    ("PhyCoh_High_pct",  "High\\%", True,  ".1f"),
    ("Davies_Bouldin",   "DB",      False, ".2f"),
]


# ============================================================================
# Data Loading
# ============================================================================
def load_all_results(results_dir):
    """Load all JSON result files into a nested dict: {level: {method: data}}.

    V2 JSON format:
      - "method" (not "method_name")
      - "level": "order" for both BR and ECoF
      - "taxonomy": "betancur" or "ecof"
      - "K_discovered" (lowercase)
      - "FMI" (not "Fowlkes_Mallows")
    """
    results = defaultdict(dict)

    for filepath in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(filepath) as f:
            data = json.load(f)

        method = data["method"]
        level = data.get("level", "unknown")
        taxonomy = data.get("taxonomy", "betancur")

        # Map order+ecof to order_ecof level key
        if level == "order" and taxonomy == "ecof":
            level = "order_ecof"

        results[level][method] = data

    return dict(results)


# ============================================================================
# CSV Generation
# ============================================================================
def generate_csv(results, output_dir):
    """Generate one CSV file per taxonomic level with all 22+ metrics."""
    os.makedirs(output_dir, exist_ok=True)

    csv_metrics = [
        "NMI", "ARI", "FMI", "V_Measure", "Homogeneity", "Completeness",
        "Purity", "Accuracy_pct",
        "BCubed_F1", "BCubed_Precision", "BCubed_Recall",
        "ELM_F1", "ELM_Precision", "ELM_Recall",
        "TCQ", "TCQ_Purity", "TCQ_Fragmentation", "TCQ_Retrieval",
        "INP", "FCR", "CR",
        "Silhouette", "Davies_Bouldin", "Calinski_Harabasz", "Dunn_Index",
        "PhyCoh_Overall", "PhyCoh_High_pct", "PhyCoh_pct_UB",
        "Inter_Intra_Ratio", "VPD_Correlation",
        "K_true", "K_discovered", "K_Error_pct",
    ]

    for level_key, level_info in LEVELS.items():
        if level_key not in results:
            print(f"  WARNING: No results for level '{level_key}'")
            continue

        level_data = results[level_key]
        csv_path = os.path.join(output_dir, f"comparison_v2_{level_key}.csv")

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["Method", "Type", "Group"] + csv_metrics
            writer.writerow(header)

            # Sort by group then method name
            methods_sorted = sorted(
                level_data.items(),
                key=lambda x: (
                    METHOD_INFO.get(x[0], {}).get("group", 99),
                    x[0]
                )
            )

            for method_name, data in methods_sorted:
                info = METHOD_INFO.get(method_name, {"type": "Unknown", "group": 99})
                row = [method_name, info["type"], info["group"]]
                for metric_key in csv_metrics:
                    val = data.get(metric_key, None)
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        row.append("")
                    else:
                        row.append(val)
                writer.writerow(row)

        print(f"  CSV: {csv_path} ({len(level_data)} methods)")


# ============================================================================
# LaTeX Table Generation
# ============================================================================
def fmt_val(val, fmt_spec):
    """Format a metric value for LaTeX."""
    if val is None:
        return "---"
    if isinstance(val, float) and math.isnan(val):
        return "---"
    if fmt_spec == ".3f":
        if abs(val) < 0.001 and val != 0:
            return "$<$0.001"
        return f"{val:{fmt_spec}}"
    elif fmt_spec == ".2f":
        return f"{val:{fmt_spec}}"
    elif fmt_spec == ".1f":
        return f"{val:{fmt_spec}}"
    return str(val)


def fmt_k(val):
    """Format K values with thousand separators."""
    if val is None:
        return "---"
    val = int(val)
    if val >= 1000:
        return f"{val:,}".replace(",", "{,}")
    return str(val)


def fmt_kerr(val):
    """Format K error percentage."""
    if val is None:
        return "---"
    if abs(val) < 0.05:
        return "0.0"
    return f"{val:+.1f}" if val != 0 else "0.0"


def find_best_and_second(values_dict, higher_is_better):
    """Find best and second-best method for a metric.

    Returns (best_method, second_method) or (None, None) if insufficient data.
    """
    valid = {}
    for method, val in values_dict.items():
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        valid[method] = val

    if len(valid) < 2:
        return (list(valid.keys())[0] if valid else None, None)

    sorted_methods = sorted(
        valid.items(),
        key=lambda x: x[1],
        reverse=higher_is_better
    )

    return sorted_methods[0][0], sorted_methods[1][0]


def generate_latex_table_single_level(results, level_key, level_info, include_type_col=True):
    """Generate LaTeX table body for a single taxonomic level, all methods."""
    if level_key not in results:
        return "", [], "", 0

    level_data = results[level_key]

    # Determine best/second-best for each metric
    best = {}
    second = {}
    for metric_key, display, higher_better, fmt_spec in TABLE_METRICS:
        vals = {}
        for method, data in level_data.items():
            v = data.get(metric_key, None)
            # Exclude catastrophic failures from best/second computation
            nmi = data.get("NMI", 0)
            if nmi is not None and nmi > 0.01:
                vals[method] = v
        best[metric_key], second[metric_key] = find_best_and_second(vals, higher_better)

    # K_Error_pct: only Auto-K methods (group 4) eligible for bold/underline
    k_err_vals = {}
    for method, data in level_data.items():
        k_err = data.get("K_Error_pct", None)
        nmi = data.get("NMI", 0)
        info = METHOD_INFO.get(method, {"group": 99})
        if (k_err is not None and nmi is not None and nmi > 0.01
                and info.get("group", 99) == 4):
            k_err_vals[method] = abs(k_err)
    k_err_best, k_err_second = find_best_and_second(k_err_vals, False)

    # Column count: Method + Type? + metrics + K_disc + K_Err
    ncols = 1 + (1 if include_type_col else 0) + len(TABLE_METRICS) + 2
    col_spec = "l" + ("l" if include_type_col else "") + "c" * (len(TABLE_METRICS) + 2)

    # Header
    header_parts = [r"\textbf{Method}"]
    if include_type_col:
        header_parts.append(r"\textbf{Type}")
    for _, display, higher_better, _ in TABLE_METRICS:
        arrow = r"$\uparrow$" if higher_better else r"$\downarrow$"
        header_parts.append(f"\\textbf{{{display}}}{arrow}")
    header_parts.append(r"$\bm{K_{\text{disc}}}$")
    header_parts.append(r"$\bm{K_{\text{Err}}}$ \textbf{(\%)}")

    header = " & ".join(header_parts) + r" \\"

    # Sort methods by group, then by NMI descending within group
    methods_sorted = sorted(
        level_data.items(),
        key=lambda x: (
            METHOD_INFO.get(x[0], {}).get("group", 99),
            -(x[1].get("NMI", 0) or 0)
        )
    )

    # Group labels
    group_labels = {
        1: "Supervised / Semi-Supervised",
        2: "Classical Clustering (Oracle $K$)",
        3: "Deep Clustering",
        4: "Auto-$K$ Methods",
    }

    rows = []
    current_group = None

    for method_name, data in methods_sorted:
        info = METHOD_INFO.get(method_name, {"type": "?", "group": 99, "cite": "", "display": method_name})
        group = info["group"]

        # Group separator
        if group != current_group:
            if current_group is not None:
                rows.append(r"    \noalign{\vskip 2pt}")
            group_name = group_labels.get(group, "Other")
            rows.append(r"    \rowcolor{gray!10}")
            rows.append(f"    \\multicolumn{{{ncols}}}{{c}}{{\\rule[-0.8ex]{{0pt}}{{2.6ex}}\\textbf{{{group_name}}}}} \\\\")
            rows.append(r"    \noalign{\vskip 1pt}")
            current_group = group

        # Method name with citation
        cite = info.get("cite", "")
        display = info.get("display", method_name)
        if cite:
            method_str = f"{display}~\\cite{{{cite}}}"
        else:
            method_str = display

        # Build row
        parts = [f"    {method_str}"]
        if include_type_col:
            parts.append(info["type"])

        # Metric values
        for metric_key, display_name, higher_better, fmt_spec in TABLE_METRICS:
            val = data.get(metric_key, None)
            formatted = fmt_val(val, fmt_spec)

            if method_name == best.get(metric_key):
                formatted = f"\\textbf{{{formatted}}}"
            elif method_name == second.get(metric_key):
                formatted = f"\\underline{{{formatted}}}"

            parts.append(formatted)

        # K_discovered (lowercase in v2)
        k_disc = data.get("K_discovered", None)
        k_disc_str = fmt_k(k_disc)
        parts.append(k_disc_str)

        # K_Error_pct
        k_err = data.get("K_Error_pct", None)
        k_err_str = fmt_kerr(k_err)
        if method_name == k_err_best:
            k_err_str = f"\\textbf{{{k_err_str}}}"
        elif method_name == k_err_second:
            k_err_str = f"\\underline{{{k_err_str}}}"
        parts.append(k_err_str)

        rows.append(" & ".join(parts) + r" \\")

    return header, rows, col_spec, ncols


def generate_full_table(results, level_key, level_info, table_num, caption_extra=""):
    """Generate a complete LaTeX table* environment."""
    header, rows, col_spec, ncols = generate_latex_table_single_level(
        results, level_key, level_info, include_type_col=True
    )
    if not rows:
        return ""

    level_label = level_info["label"]
    k_label = level_info["K_label"]
    n_methods = sum(1 for r in rows if r.strip().endswith(r"\\") and "multicolumn" not in r)

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"  \renewcommand{\arraystretch}{1.08}")
    lines.append(r"  \setlength{\tabcolsep}{5pt}")
    lines.append(f"  \\caption{{Comparison of clustering methods at {level_label} level ($K = {k_label}$){caption_extra}}}")
    lines.append(r"  \vspace{-3mm}")
    lines.append(f"  \\label{{tab:v2_{level_key}}}")
    lines.append(r"  \centering")
    lines.append(r"  \small")
    lines.append(f"  \\begin{{tabular}}{{@{{}}{col_spec}@{{}}}}")
    lines.append(r"    \toprule")
    lines.append(f"    {header}")
    lines.append(r"    \midrule")
    for row in rows:
        lines.append(f"    {row}")
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"  \vspace{0.3em}")
    lines.append(r"")
    lines.append(r"  \raggedright")
    lines.append(r"  \footnotesize")
    lines.append(r"  \textit{Note:} " + _table_note(level_key))
    lines.append(r"\end{table*}")

    return "\n".join(lines)


def _table_note(level_key):
    """Generate the table footnote."""
    base = (
        "All methods evaluated on DINOv3-7B CLS embeddings (4096-dim, 512px). "
        "B$^3$ = BCubed F1; ELM = Element-Centric F1; "
        "NMI = Normalized Mutual Information; ARI = Adjusted Rand Index; "
        "FMI = Fowlkes-Mallows Index; "
        "TCQ = Taxonomic Cluster Quality (Purity$\\times$Fragmentation$\\times$Retrieval); "
        "High\\% = \\% of clusters with PhyCoh $\\geq 0.8$; "
        "DB = Davies-Bouldin Index~\\cite{davies1979cluster}. "
        "\\textbf{Bold} = best; \\underline{underline} = second best "
        "(excluding catastrophic failures with NMI $\\approx 0$). "
        "Oracle-$K$ methods use ground-truth $K$; Auto-$K$ methods discover $K$ automatically. "
    )
    if "ecof" in level_key:
        base += "Order-level evaluation under ECoF~\\cite{fricke2026ecof} taxonomy. "
    elif level_key == "order":
        base += "Order-level evaluation under Betancur-R~\\cite{betancurr2017phylogenetic} taxonomy. "
    return base


def generate_dual_order_table(results):
    """Generate a combined Order table with both Betancur-R and ECoF columns."""
    if "order" not in results or "order_ecof" not in results:
        print("  WARNING: Missing order-level results for dual taxonomy table")
        return ""

    br_data = results["order"]
    ecof_data = results["order_ecof"]

    # Get union of all methods
    all_methods = sorted(set(list(br_data.keys()) + list(ecof_data.keys())),
                         key=lambda m: (METHOD_INFO.get(m, {}).get("group", 99), m))

    # Compact metrics for dual table (fewer columns to fit both taxonomies)
    dual_metrics = [
        ("NMI",              "NMI",     True,  ".3f"),
        ("ARI",              "ARI",     True,  ".3f"),
        ("PhyCoh_Overall",   "PhyCoh",  True,  ".3f"),
        ("PhyCoh_High_pct",  "Hi\\%",   True,  ".1f"),
        ("Davies_Bouldin",   "DB",      False, ".2f"),
    ]

    # Find best/second for each taxonomy
    def get_best_second(data, metrics):
        bs = {}
        for mk, _, hb, _ in metrics:
            vals = {m: data[m].get(mk) for m in data
                    if data[m].get("NMI", 0) and data[m].get("NMI", 0) > 0.01
                    and data[m].get(mk) is not None
                    and not (isinstance(data[m].get(mk), float) and math.isnan(data[m].get(mk)))}
            b, s = find_best_and_second(vals, hb)
            bs[mk] = (b, s)
        # K error - only Auto-K methods (group 4)
        k_vals = {m: abs(data[m].get("K_Error_pct", 999)) for m in data
                  if data[m].get("NMI", 0) and data[m].get("NMI", 0) > 0.01
                  and data[m].get("K_Error_pct") is not None
                  and METHOD_INFO.get(m, {}).get("group", 99) == 4}
        b, s = find_best_and_second(k_vals, False)
        bs["K_Error_pct"] = (b, s)
        return bs

    br_best = get_best_second(br_data, dual_metrics)
    ecof_best = get_best_second(ecof_data, dual_metrics)

    # Columns: Method | Type | BR: NMI ARI PhyCoh Hi% DB K_d K_e | ECoF: same
    n_metric_cols = len(dual_metrics) + 2  # +2 for K_disc, K_Err
    ncols = 2 + 2 * n_metric_cols  # Method + Type + 2x(metrics+K)

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"  \renewcommand{\arraystretch}{1.05}")
    lines.append(r"  \setlength{\tabcolsep}{3.5pt}")
    lines.append(r"  \caption{Dual-Taxonomy Order-Level Comparison: Betancur-R ($K=68$) vs.\ ECoF ($K=62$)}")
    lines.append(r"  \vspace{-3mm}")
    lines.append(r"  \label{tab:v2_order_dual}")
    lines.append(r"  \centering")
    lines.append(r"  \scriptsize")

    col_spec = "ll" + "|" + "c" * n_metric_cols + "|" + "c" * n_metric_cols
    lines.append(f"  \\begin{{tabular}}{{@{{}}{col_spec}@{{}}}}")
    lines.append(r"    \toprule")

    # Multi-row header
    lines.append(f"    & & \\multicolumn{{{n_metric_cols}}}{{c|}}{{\\textbf{{Betancur-R ($K=68$)}}}} & \\multicolumn{{{n_metric_cols}}}{{c}}{{\\textbf{{ECoF ($K=62$)}}}} \\\\")
    lines.append(r"    \cmidrule(lr){3-" + str(2 + n_metric_cols) + r"} \cmidrule(l){" + str(3 + n_metric_cols) + r"-" + str(2 + 2 * n_metric_cols) + r"}")

    # Sub-header
    parts = [r"\textbf{Method}", r"\textbf{Type}"]
    for _ in range(2):
        for _, display, hb, _ in dual_metrics:
            arrow = r"$\uparrow$" if hb else r"$\downarrow$"
            parts.append(f"\\textbf{{{display}}}{arrow}")
        parts.append(r"$\bm{K_d}$")
        parts.append(r"$\bm{K_e}$\%")
    lines.append("    " + " & ".join(parts) + r" \\")
    lines.append(r"    \midrule")

    # Group and sort
    group_labels = {
        1: "Supervised / Semi-Supervised",
        2: "Classical Clustering (Oracle $K$)",
        3: "Deep Clustering",
        4: "Auto-$K$ Methods",
    }

    methods_sorted = sorted(
        all_methods,
        key=lambda m: (
            METHOD_INFO.get(m, {}).get("group", 99),
            -(br_data.get(m, {}).get("NMI", 0) or 0)
        )
    )

    current_group = None
    for method_name in methods_sorted:
        info = METHOD_INFO.get(method_name, {"type": "?", "group": 99, "cite": "", "display": method_name})
        group = info["group"]

        if group != current_group:
            if current_group is not None:
                lines.append(r"    \noalign{\vskip 1pt}")
            group_name = group_labels.get(group, "Other")
            lines.append(r"    \rowcolor{gray!10}")
            lines.append(f"    \\multicolumn{{{ncols}}}{{c}}{{\\rule[-0.8ex]{{0pt}}{{2.6ex}}\\textbf{{{group_name}}}}} \\\\")
            lines.append(r"    \noalign{\vskip 1pt}")
            current_group = group

        cite = info.get("cite", "")
        display = info.get("display", method_name)
        method_str = f"{display}~\\cite{{{cite}}}" if cite else display

        parts = [f"    {method_str}", info["type"]]

        # BR and ECoF columns
        for taxonomy_data, taxonomy_best in [(br_data, br_best), (ecof_data, ecof_best)]:
            data = taxonomy_data.get(method_name, {})
            for mk, _, hb, fs in dual_metrics:
                val = data.get(mk, None)
                formatted = fmt_val(val, fs)
                b, s = taxonomy_best.get(mk, (None, None))
                if method_name == b:
                    formatted = f"\\textbf{{{formatted}}}"
                elif method_name == s:
                    formatted = f"\\underline{{{formatted}}}"
                parts.append(formatted)

            # K_disc (lowercase in v2)
            k_disc = data.get("K_discovered", None)
            parts.append(fmt_k(k_disc) if k_disc is not None else "---")

            # K_err
            k_err = data.get("K_Error_pct", None)
            k_err_str = fmt_kerr(k_err) if k_err is not None else "---"
            b, s = taxonomy_best.get("K_Error_pct", (None, None))
            if method_name == b:
                k_err_str = f"\\textbf{{{k_err_str}}}"
            elif method_name == s:
                k_err_str = f"\\underline{{{k_err_str}}}"
            parts.append(k_err_str)

        lines.append(" & ".join(parts) + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"  \vspace{0.3em}")
    lines.append(r"")
    lines.append(r"  \raggedright")
    lines.append(r"  \footnotesize")
    lines.append(r"  \textit{Note:} Dual-taxonomy evaluation with Betancur-R~\cite{betancurr2017phylogenetic} ($K=68$ orders) and ECoF~\cite{fricke2026ecof} ($K=62$ orders). All methods use DINOv3-7B CLS embeddings. \textbf{Bold} = best; \underline{underline} = second best (excluding catastrophic failures with NMI $\approx 0$). $K_d$ = discovered clusters; $K_e$\% = $K$ error percentage.")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


# ============================================================================
# Summary Statistics
# ============================================================================
def print_summary(results):
    """Print a summary of results across all levels."""
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    for level_key in ["species", "genus", "family", "order", "order_ecof"]:
        if level_key not in results:
            continue
        level_data = results[level_key]
        level_info = LEVELS[level_key]

        print(f"\n--- {level_info['label']} (K = {level_info['K_true']}) ---")
        print(f"{'Method':<25s} {'Type':<12s} {'B3-F1':>8s} {'ELM':>8s} {'NMI':>8s} {'ARI':>8s} "
              f"{'FMI':>8s} {'TCQ':>8s} {'INP':>8s} {'High%':>8s} {'DB':>8s} "
              f"{'K_disc':>8s} {'K_Err%':>8s}")
        print("-" * 137)

        sorted_methods = sorted(
            level_data.items(),
            key=lambda x: (METHOD_INFO.get(x[0], {}).get("group", 99), -(x[1].get("NMI", 0) or 0))
        )

        for method, data in sorted_methods:
            info = METHOD_INFO.get(method, {"type": "?", "group": 99})
            b3f1 = data.get("BCubed_F1", 0) or 0
            elm = data.get("ELM_F1", 0) or 0
            nmi = data.get("NMI", 0) or 0
            ari = data.get("ARI", 0) or 0
            fmi = data.get("FMI", 0) or 0
            tcq = data.get("TCQ", 0) or 0
            inp = data.get("INP", 0) or 0
            highpct = data.get("PhyCoh_High_pct", 0) or 0
            db = data.get("Davies_Bouldin", 0) or 0
            k_disc = data.get("K_discovered", "?")
            k_err = data.get("K_Error_pct", None)
            k_err_str = f"{k_err:+.1f}" if k_err is not None else "---"

            print(f"{method:<25s} {info['type']:<12s} {b3f1:>8.3f} {elm:>8.3f} {nmi:>8.3f} "
                  f"{ari:>8.3f} {fmi:>8.3f} {tcq:>8.3f} {inp:>8.3f} {highpct:>8.1f} "
                  f"{db:>8.2f} {str(k_disc):>8s} {k_err_str:>8s}")

    # Catastrophic failures
    print("\n--- CATASTROPHIC FAILURES (NMI < 0.01) ---")
    for level_key in ["species", "genus", "family", "order", "order_ecof"]:
        if level_key not in results:
            continue
        failures = []
        for method, data in results[level_key].items():
            nmi = data.get("NMI", 0) or 0
            if nmi < 0.01:
                k_disc = data.get("K_discovered", "?")
                failures.append(f"{method}(K={k_disc})")
        if failures:
            print(f"  {level_key}: {', '.join(failures)}")

    # Missing methods per level
    all_methods = set(METHOD_INFO.keys())
    print("\n--- MISSING METHODS ---")
    for level_key in ["species", "genus", "family", "order", "order_ecof"]:
        if level_key not in results:
            print(f"  {level_key}: ENTIRE LEVEL MISSING")
            continue
        present = set(results[level_key].keys())
        missing = all_methods - present
        if missing:
            print(f"  {level_key}: {', '.join(sorted(missing))}")


# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 80)
    print("Table Generation v2")
    print("=" * 80)

    # Load data
    print(f"\nLoading results from: {RESULTS_DIR}")
    results = load_all_results(RESULTS_DIR)
    print(f"  Levels found: {list(results.keys())}")
    for level, data in results.items():
        print(f"  {level}: {len(data)} methods")

    # Generate CSVs
    print(f"\nGenerating CSV files in: {OUTPUT_DIR}")
    generate_csv(results, OUTPUT_DIR)

    # Generate LaTeX tables
    print(f"\nGenerating LaTeX tables...")

    # Table: Species level
    species_table = generate_full_table(
        results, "species", LEVELS["species"],
        table_num="S2",
        caption_extra=" on the Ensemble Fishes Dataset~\\cite{veiga2024marine}"
    )
    species_path = os.path.join(OUTPUT_DIR, "table_species_v2.tex")
    with open(species_path, "w") as f:
        f.write(species_table)
    print(f"  LaTeX: {species_path}")

    # Table: Genus level
    genus_table = generate_full_table(
        results, "genus", LEVELS["genus"],
        table_num="S3"
    )
    genus_path = os.path.join(OUTPUT_DIR, "table_genus_v2.tex")
    with open(genus_path, "w") as f:
        f.write(genus_table)
    print(f"  LaTeX: {genus_path}")

    # Table: Family level
    family_table = generate_full_table(
        results, "family", LEVELS["family"],
        table_num="S4"
    )
    family_path = os.path.join(OUTPUT_DIR, "table_family_v2.tex")
    with open(family_path, "w") as f:
        f.write(family_table)
    print(f"  LaTeX: {family_path}")

    # Table: Order level (Betancur-R)
    order_table = generate_full_table(
        results, "order", LEVELS["order"],
        table_num="S5",
        caption_extra=" under Betancur-R Taxonomy~\\cite{betancurr2017phylogenetic}"
    )
    order_path = os.path.join(OUTPUT_DIR, "table_order_br_v2.tex")
    with open(order_path, "w") as f:
        f.write(order_table)
    print(f"  LaTeX: {order_path}")

    # Table: Order level (ECoF)
    order_ecof_table = generate_full_table(
        results, "order_ecof", LEVELS["order_ecof"],
        table_num="",
        caption_extra=" under ECoF Taxonomy~\\cite{fricke2026ecof}"
    )
    order_ecof_path = os.path.join(OUTPUT_DIR, "table_order_ecof_v2.tex")
    with open(order_ecof_path, "w") as f:
        f.write(order_ecof_table)
    print(f"  LaTeX: {order_ecof_path}")

    # Table: Dual taxonomy order comparison
    dual_table = generate_dual_order_table(results)
    dual_path = os.path.join(OUTPUT_DIR, "table_order_dual_v2.tex")
    with open(dual_path, "w") as f:
        f.write(dual_table)
    print(f"  LaTeX: {dual_path}")

    # Print summary
    print_summary(results)

    print("\n" + "=" * 80)
    print(f"DONE - Generated files in: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
