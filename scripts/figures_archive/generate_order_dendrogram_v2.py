#!/usr/bin/env python3
"""
Generate Fig. S3 (v2): Order-Level UPGMA Dendrogram

Notes:
  - Cell 38 (counted from 0) of the sanity-check notebook
    (results/source_runs/sanity_check_results/sanity_check_7b_512px_v4n_executed.ipynb)
    built the Order-level dendrogram with method="ward"
  - CPCC=0.840 belongs to Average linkage (UPGMA), NOT Ward (CPCC=0.528)

This script:
  - Rebuild order-level dendrogram with method="average" (UPGMA)
  - Set y-axis label to "Average Linkage Distance (cosine)"
  - Add CPCC annotation (0.840, computed from species-level distances)
  - Figure caption: "Order-level UPGMA dendrogram from DINOv3-7B CLS
    species centroids (68 orders, Betancur-R). CPCC = 0.840."

Evidence:
  - DINOv3-7B_fast_metrics.json: species_average = 0.8403571454759211
  - diagnose_cophenetic_fast.py output confirms Average-linkage CPCC ≈ 0.84
  - Notebook cell 52 output: "Species dendrogram (Average): 0.8404"

Author: Ricardo J. M. Veiga
Output:
  <CRESCO8_ROOT>/manuscript/figures/figure8_order_dendrogram_upgma_v2.pdf
  <CRESCO8_ROOT>/manuscript/figures/figure8_order_dendrogram_upgma_v2.png
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for HPC

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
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
    'xtick.labelsize': 7,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.grid': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# width of a two-column figure
DOUBLE_COL_WIDTH = 7.16  # inches (full width - needed for 68 leaf labels)

# Color palette
COLORS = {
    'c5_autohier': '#2166AC',
    'neutral': '#999999',
    'highlight': '#B2182B',
}

# ============================================================================
# Data paths
# ============================================================================

BASE_DIR = "<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/00_embeddings"
EMB_PATH = f"{BASE_DIR}/dinov3_7b_ssl_v2.3_512px/cls_embeddings.npy"
PATHS_JSON = f"{BASE_DIR}/dinov3_7b_ssl_v2.3_512px/paths.json"
TAXONOMY_CSV = f"{BASE_DIR}/metadata/species_taxonomy_table.csv"
TAXONOMY_DUAL_CSV = f"{BASE_DIR}/metadata/species_order_mapping_dual_taxonomy.csv"

OUTPUT_BASE = "<CRESCO8_ROOT>/manuscript/figures/figure8_order_dendrogram_upgma_v2"

# ============================================================================
# Load embeddings and taxonomy
# ============================================================================

print("Loading embeddings (mmap)...")
embeddings = np.load(EMB_PATH, mmap_mode='r')
print(f"  Shape: {embeddings.shape}")

print("Loading paths.json...")
with open(PATHS_JSON) as f:
    paths_data = json.load(f)

# paths_data may be a list of paths
if isinstance(paths_data, list):
    paths_list = paths_data
else:
    paths_list = paths_data.get('paths', paths_data.get('image_paths', []))

print(f"  Paths: {len(paths_list)}")

# Extract species names from paths
# Paths are like: .../images/Labriformes/Acantholabrus_palloni/imgXXX.jpg
# species = genus_species from directory name
def species_from_path(p):
    """Extract 'Genus species' from path like .../Genus_species/imgXXX.jpg"""
    parts = p.replace('\\', '/').split('/')
    # The species folder is the second-to-last part
    sp_raw = parts[-2] if len(parts) >= 2 else parts[-1]
    return sp_raw.replace('_', ' ')

species_from_paths = [species_from_path(p) for p in paths_list]

# Load taxonomy table (Betancur-R 2017 orders)
print("Loading taxonomy...")
tax_df = pd.read_csv(TAXONOMY_CSV)
# Build species -> order mapping using Betancur-R taxonomy when available
dual_df = pd.read_csv(TAXONOMY_DUAL_CSV)

# Primary: use dual taxonomy (Betancur-R 2017)
sp_to_order = {}
for _, row in dual_df.iterrows():
    sp = row['Species']
    order = row['Order_BetancurR2017']
    if pd.notna(order) and str(order).strip():
        sp_to_order[sp] = str(order).strip()
    else:
        # Fallback to ECoF
        sp_to_order[sp] = str(row.get('Order_ECoF2026', 'Unknown')).strip()

# Also build from basic taxonomy for any missing
for _, row in tax_df.iterrows():
    sp = row['Species']
    if sp not in sp_to_order:
        sp_to_order[sp] = str(row['Order']).strip()

print(f"  Species in taxonomy: {len(sp_to_order)}")

# ============================================================================
# Compute species centroids (mean-pool per species)
# ============================================================================

print("Computing species centroids...")
unique_species = sorted(set(sp for sp in species_from_paths if sp in sp_to_order))
print(f"  Species with taxonomy: {len(unique_species)}")

# Build species -> embedding indices mapping
sp_to_indices = {}
for idx, sp in enumerate(species_from_paths):
    if sp in sp_to_order:
        if sp not in sp_to_indices:
            sp_to_indices[sp] = []
        sp_to_indices[sp].append(idx)

# Compute centroids
sp_names = sorted(sp_to_indices.keys())
n_sp = len(sp_names)
print(f"  Computing {n_sp} species centroids...")

dim = embeddings.shape[1]
species_centroids = np.zeros((n_sp, dim), dtype=np.float32)
for i, sp in enumerate(sp_names):
    idxs = sp_to_indices[sp]
    species_centroids[i] = embeddings[idxs].mean(axis=0)
    # L2-normalize
    norm = np.linalg.norm(species_centroids[i])
    if norm > 1e-8:
        species_centroids[i] /= norm

print(f"  Centroids shape: {species_centroids.shape}")

# ============================================================================
# Compute order-level centroids
# ============================================================================

print("Computing order-level centroids...")
order_for_species = [sp_to_order[sp] for sp in sp_names]
unique_orders = sorted(set(order_for_species))
n_orders = len(unique_orders)
print(f"  Orders: {n_orders}")

order_centroids = np.zeros((n_orders, dim), dtype=np.float32)
order_sizes = []
for oi, order in enumerate(unique_orders):
    mask = np.array([o == order for o in order_for_species], dtype=bool)
    c = species_centroids[mask].mean(axis=0)
    norm = np.linalg.norm(c)
    if norm > 1e-8:
        order_centroids[oi] = c / norm
    order_sizes.append(int(mask.sum()))

print(f"  Order centroids shape: {order_centroids.shape}")
print(f"  Top-5 orders: {sorted(zip(order_sizes, unique_orders), reverse=True)[:5]}")

# ============================================================================
# Compute UPGMA (average linkage) dendrogram on order centroids
# ============================================================================

print("Building UPGMA dendrogram on order centroids...")
dist_order = pdist(order_centroids, metric="cosine")
Z_order = linkage(dist_order, method="average")  # UPGMA

# Cophenetic correlation on order-level dendrogram
cpcc_order, _ = cophenet(Z_order, dist_order)
print(f"  Order-level UPGMA CPCC: {cpcc_order:.4f}")

# Also report the species-level CPCC (from JSON, the validated value)
CPCC_SPECIES_UPGMA = 0.840  # From DINOv3-7B_fast_metrics.json: species_average = 0.8403571454759211
print(f"  Species-level UPGMA CPCC (from JSON): {CPCC_SPECIES_UPGMA:.3f}")

# ============================================================================
# Generate Figure
# ============================================================================

print("Generating figure...")

# Use full-width (double column) for 68 leaf labels to be readable
fig_height = 4.5  # inches
fig, ax = plt.subplots(figsize=(DOUBLE_COL_WIDTH, fig_height))

# Build leaf labels: "OrderName (Nsp)"
labels_dend = [
    f"{order} ({n}sp)"
    for order, n in zip(unique_orders, order_sizes)
]

# Color threshold at 70% of max merge height (standard for visual grouping)
color_threshold = 0.7 * float(Z_order[:, 2].max())

dn = dendrogram(
    Z_order,
    labels=labels_dend,
    leaf_rotation=90,
    leaf_font_size=6.5,
    ax=ax,
    color_threshold=color_threshold,
    above_threshold_color=COLORS['neutral'],
)

# Y-axis label: UPGMA uses "Average Linkage Distance"
ax.set_ylabel("Average Linkage Distance (cosine)", fontsize=10)
ax.set_title(
    f"Order-Level UPGMA Dendrogram ({n_orders} orders from {n_sp} species centroids)",
    fontsize=11,
    pad=6,
)
ax.tick_params(axis='x', labelsize=6.5)
ax.tick_params(axis='y', labelsize=8)

# Add CPCC annotation in top-right corner (species-level CPCC as in caption)
ax.text(
    0.99, 0.98,
    f"CPCC = {CPCC_SPECIES_UPGMA:.3f} (species-level, UPGMA)",
    transform=ax.transAxes,
    ha='right', va='top',
    fontsize=8,
    style='italic',
    color='#333333',
)

plt.tight_layout()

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
print(f"  Orders: {n_orders} (expected: 68 for Betancur-R 2017)")
print(f"  Species: {n_sp} (expected: ~2540)")
print(f"  Linkage method: AVERAGE (UPGMA)")
print(f"  Y-axis label: 'Average Linkage Distance (cosine)'")
print(f"  CPCC annotation: {CPCC_SPECIES_UPGMA:.3f} (species-level, from JSON)")
print(f"  Order-level CPCC: {cpcc_order:.4f}")
