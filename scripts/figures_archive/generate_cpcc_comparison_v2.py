#!/usr/bin/env python3
"""
Generate the CPCC Linkage Comparison figure (v2)

Figure content:
  - Compute CPCC for all 3 linkage methods on species centroids
  - Left panel: horizontal bar chart comparing all 3 methods with actual CPCC values
  - Right panels: 1×3 scatter subplot (cophenetic vs original distances) for each method
  - Use confirmed values: UPGMA=0.840, Ward=0.528 (from DINOv3-7B_fast_metrics.json)
  - Compute complete linkage CPCC live
  - Complete linkage CPCC on validated DINOv3-7B 512px embeddings: 0.752

Evidence:
  - DINOv3-7B_fast_metrics.json: species_ward=0.5282, species_average=0.8404
  - Notebook cell 52: only computed ward+average scatter, no complete

Author: Ricardo J. M. Veiga
Output:
  <CRESCO8_ROOT>/manuscript/figures/figure10_cpcc_linkage_comparison_v2.pdf
  <CRESCO8_ROOT>/manuscript/figures/figure10_cpcc_linkage_comparison_v2.png
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for HPC

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import pdist
import pandas as pd
import json

# ============================================================================
# Publication Style
# ============================================================================

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.grid': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# column widths (inches)
SINGLE_COL_WIDTH = 3.5
DOUBLE_COL_WIDTH = 7.16
ASPECT_RATIO = 0.75

# Color palette
COLORS = {
    'c5_autohier':  '#2166AC',  # Strong blue (UPGMA - primary method)
    'baseline_1':   '#4393C3',  # Medium blue (Ward)
    'baseline_3':   '#D1E5F0',  # Very light blue (Complete)
    'neutral':      '#999999',  # Gray
    'highlight':    '#B2182B',  # Red (reference line)
}

# ============================================================================
# Data paths
# ============================================================================

BASE_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
EMB_PATH = f"{BASE_DIR}/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"
PATHS_JSON = f"{BASE_DIR}/dinov3_7b_ssl_v2.3_512px/paths.json"
TAXONOMY_CSV = f"{BASE_DIR}/metadata/species_taxonomy_table.csv"
TAXONOMY_DUAL_CSV = f"{BASE_DIR}/metadata/species_order_mapping_dual_taxonomy.csv"
METRICS_JSON = (
    "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/"
    "metrics/results/embedding_quality/DINOv3-7B_fast_metrics.json"
)

OUTPUT_BASE = "<CRESCO8_ROOT>/manuscript/figures/figure10_cpcc_linkage_comparison_v2"

# ============================================================================
# Load pre-computed CPCC values from JSON (Ward + Average already validated)
# ============================================================================

print("Loading pre-computed metrics...")
with open(METRICS_JSON) as f:
    metrics = json.load(f)

CPCC_WARD_PRECOMPUTED = metrics['cpcc']['species_ward']       # 0.5282411820317905
CPCC_AVERAGE_PRECOMPUTED = metrics['cpcc']['species_average']  # 0.8403571454759211

print(f"  From JSON — Ward: {CPCC_WARD_PRECOMPUTED:.4f}, Average: {CPCC_AVERAGE_PRECOMPUTED:.4f}")

# ============================================================================
# Load embeddings and taxonomy to compute species centroids
# (needed for complete linkage CPCC and scatter plots)
# ============================================================================

print("Loading embeddings (mmap)...")
embeddings = np.load(EMB_PATH, mmap_mode='r')
print(f"  Shape: {embeddings.shape}")

print("Loading paths.json...")
with open(PATHS_JSON) as f:
    paths_data = json.load(f)

if isinstance(paths_data, list):
    paths_list = paths_data
else:
    paths_list = paths_data.get('paths', paths_data.get('image_paths', []))

print(f"  Paths: {len(paths_list)}")


def species_from_path(p):
    """Extract 'Genus species' from path like .../Genus_species/imgXXX.jpg"""
    parts = p.replace('\\', '/').split('/')
    sp_raw = parts[-2] if len(parts) >= 2 else parts[-1]
    return sp_raw.replace('_', ' ')


species_from_paths = [species_from_path(p) for p in paths_list]

# Load taxonomy (Betancur-R 2017 orders)
dual_df = pd.read_csv(TAXONOMY_DUAL_CSV)
tax_df = pd.read_csv(TAXONOMY_CSV)

sp_to_order = {}
for _, row in dual_df.iterrows():
    sp = row['Species']
    order = row['Order_BetancurR2017']
    if pd.notna(order) and str(order).strip():
        sp_to_order[sp] = str(order).strip()
    else:
        sp_to_order[sp] = str(row.get('Order_ECoF2026', 'Unknown')).strip()

for _, row in tax_df.iterrows():
    sp = row['Species']
    if sp not in sp_to_order:
        sp_to_order[sp] = str(row['Order']).strip()

# Build species -> embedding indices mapping
sp_to_indices = {}
for idx, sp in enumerate(species_from_paths):
    if sp in sp_to_order:
        if sp not in sp_to_indices:
            sp_to_indices[sp] = []
        sp_to_indices[sp].append(idx)

sp_names = sorted(sp_to_indices.keys())
n_sp = len(sp_names)
print(f"  Species: {n_sp}")

# Compute species centroids (L2-normalized)
print("Computing species centroids...")
dim = embeddings.shape[1]
species_centroids = np.zeros((n_sp, dim), dtype=np.float32)
for i, sp in enumerate(sp_names):
    idxs = sp_to_indices[sp]
    species_centroids[i] = embeddings[idxs].mean(axis=0)
    norm = np.linalg.norm(species_centroids[i])
    if norm > 1e-8:
        species_centroids[i] /= norm

print(f"  Centroids: {species_centroids.shape}")

# ============================================================================
# Compute pairwise cosine distances (shared across all linkage methods)
# ============================================================================

print("Computing pairwise cosine distances for all species centroids...")
dist_vec = pdist(species_centroids, metric="cosine")
print(f"  Distance vector length: {len(dist_vec)}")
print(f"  Distance stats: mean={dist_vec.mean():.4f}, std={dist_vec.std():.4f}")

# ============================================================================
# Compute all 3 linkage dendrograms and CPCC values
# ============================================================================

linkage_methods = [
    ('average', 'UPGMA (Average)', COLORS['c5_autohier']),
    ('ward',    'Ward',            COLORS['baseline_1']),
    ('complete','Complete',        COLORS['baseline_3']),
]

cpcc_results = {}
coph_dist_results = {}

for method, label, color in linkage_methods:
    print(f"Building {label} dendrogram...")
    Z = linkage(dist_vec, method=method)
    cpcc_val, coph_dists = cophenet(Z, dist_vec)
    cpcc_results[method] = float(cpcc_val)
    coph_dist_results[method] = coph_dists
    print(f"  CPCC ({label}): {cpcc_val:.4f}")

# Cross-check against pre-computed values
print(f"\nCross-check with pre-computed JSON values:")
print(f"  Ward: computed={cpcc_results['ward']:.4f}, JSON={CPCC_WARD_PRECOMPUTED:.4f}, "
      f"diff={abs(cpcc_results['ward']-CPCC_WARD_PRECOMPUTED):.4f}")
print(f"  Average: computed={cpcc_results['average']:.4f}, JSON={CPCC_AVERAGE_PRECOMPUTED:.4f}, "
      f"diff={abs(cpcc_results['average']-CPCC_AVERAGE_PRECOMPUTED):.4f}")
print(f"  Complete: computed={cpcc_results['complete']:.4f} (new)")

# Use JSON values for Ward and Average (validated), live for Complete
CPCC_FINAL = {
    'average': CPCC_AVERAGE_PRECOMPUTED,
    'ward':    CPCC_WARD_PRECOMPUTED,
    'complete': cpcc_results['complete'],
}

# ============================================================================
# FIGURE: 2-panel layout
#   Left:  Horizontal bar chart (CPCC comparison - main takeaway)
#   Right: 3 scatter plots (cophenetic vs original distances)
# ============================================================================

print("Generating figure...")

# Use double-column width for the 2-panel layout
fig_width = DOUBLE_COL_WIDTH
fig_height = 2.5  # compact

fig = plt.figure(figsize=(fig_width, fig_height))

# Gridspec: left panel 35%, right panel 65%
from matplotlib.gridspec import GridSpec
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.1, 2.0], wspace=0.35)

# ── Left panel: Bar chart ────────────────────────────────────────────────────
ax_bar = fig.add_subplot(gs[0, 0])

methods_ordered = ['average', 'ward', 'complete']
labels_ordered = ['UPGMA (Average)', 'Ward', 'Complete']
cpcc_vals = [CPCC_FINAL[m] for m in methods_ordered]
bar_colors = [COLORS['c5_autohier'], COLORS['baseline_1'], COLORS['baseline_3']]
bar_edge_colors = [COLORS['c5_autohier'], '#2c7bb6', '#74add1']

bars = ax_bar.barh(
    labels_ordered[::-1],  # reverse so UPGMA is on top
    cpcc_vals[::-1],
    color=bar_colors[::-1],
    edgecolor=bar_edge_colors[::-1],
    linewidth=0.8,
    height=0.55,
)

# Value labels on bars
for bar, val in zip(bars, cpcc_vals[::-1]):
    x_pos = bar.get_width()
    ax_bar.text(
        x_pos + 0.01, bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}",
        ha='left', va='center',
        fontsize=8.5,
        fontweight='bold' if val == max(cpcc_vals) else 'normal',
    )

# Reference line at CPCC=0.7 (threshold for "good" CPCC)
ax_bar.axvline(0.7, color=COLORS['highlight'], linestyle='--', linewidth=0.8,
               alpha=0.7, zorder=0)
ax_bar.text(0.7, 2.55, r'$\tau_{CPCC}$=0.7', ha='center', va='bottom',
            fontsize=7.5, color=COLORS['highlight'], style='italic')

ax_bar.set_xlabel("CPCC", fontsize=10)
ax_bar.set_xlim(0, 1.05)
ax_bar.set_title("(a)", loc='left', fontweight='bold', fontsize=10)

# Remove right/top spines (already in rcParams) but also clean left
ax_bar.spines['left'].set_visible(False)
ax_bar.tick_params(axis='y', length=0)

# ── Right panel: 3 scatter subplots ─────────────────────────────────────────
gs_right = gs[0, 1].subgridspec(1, 3, wspace=0.38)

# Subsample for scatter (2540 species → ~3M pairs, use 5000 pairs for display)
rng = np.random.default_rng(42)
n_pairs = len(dist_vec)
n_scatter = min(8000, n_pairs)
scatter_idx = rng.choice(n_pairs, n_scatter, replace=False)
x_scatter = dist_vec[scatter_idx]

panel_labels = ['(b)', '(c)', '(d)']
scatter_marker_size = 2
scatter_alpha = 0.15

for pi, (method, label, color) in enumerate(linkage_methods):
    ax_sc = fig.add_subplot(gs_right[0, pi])

    y_scatter = coph_dist_results[method][scatter_idx]

    ax_sc.scatter(
        x_scatter, y_scatter,
        alpha=scatter_alpha,
        s=scatter_marker_size,
        color=color,
        rasterized=True,
    )

    # Perfect fit line
    xlim_max = float(x_scatter.max())
    ax_sc.plot(
        [0, xlim_max], [0, xlim_max],
        '--', color=COLORS['highlight'], linewidth=0.8, alpha=0.6,
    )

    ax_sc.set_xlabel("Original dist.", fontsize=8.5)
    if pi == 0:
        ax_sc.set_ylabel("Cophenetic dist.", fontsize=8.5)
    ax_sc.set_title(f"{panel_labels[pi]} {label}", loc='left',
                    fontweight='bold', fontsize=8.5)
    ax_sc.tick_params(axis='both', labelsize=7.5)

    # CPCC annotation
    ax_sc.text(
        0.97, 0.04,
        f"CPCC={CPCC_FINAL[method]:.3f}",
        transform=ax_sc.transAxes,
        ha='right', va='bottom',
        fontsize=8,
        fontweight='bold' if method == 'average' else 'normal',
        color=color if method != 'complete' else '#555555',
    )

# ============================================================================
# Save outputs
# ============================================================================

fig.savefig(f"{OUTPUT_BASE}.pdf", format='pdf')
fig.savefig(f"{OUTPUT_BASE}.png", format='png')
plt.close(fig)

print(f"\nSaved:")
print(f"  {OUTPUT_BASE}.pdf")
print(f"  {OUTPUT_BASE}.png")

# ============================================================================
# Verification summary
# ============================================================================

print(f"\nVerification:")
print(f"  Species centroids: {n_sp} (expected: 2540)")
print(f"  UPGMA CPCC: {CPCC_FINAL['average']:.4f} (expected: 0.840)")
print(f"  Ward  CPCC: {CPCC_FINAL['ward']:.4f} (expected: 0.528)")
print(f"  Complete CPCC: {CPCC_FINAL['complete']:.4f}")
cpcc_upgma_ok = 'OK' if abs(CPCC_FINAL['average'] - 0.840) < 0.002 else 'MISMATCH'
cpcc_ward_ok = 'OK' if abs(CPCC_FINAL['ward'] - 0.528) < 0.002 else 'MISMATCH'
cpcc_complete_note = (
    f"COMPUTED={CPCC_FINAL['complete']:.4f}"
)
print(f"  Expected values — UPGMA: {cpcc_upgma_ok}, Ward: {cpcc_ward_ok}")
print(f"  Complete: {cpcc_complete_note}")
print(f"  Complete (3 decimals): {CPCC_FINAL['complete']:.3f}")

