#!/usr/bin/env python3
"""
Generate cross-model scaling comparison figure (v5).

Shows how DINOv3 model size (22M -> 6.7B params) improves:
  (a) kNN@1 retrieval accuracy across taxonomic levels
  (b) K-means NMI at oracle K
  (c) Hierarchical structure quality (triplet, CPCC, INP)
  (d) Embedding space utilization (RankMe, MAP@5)

All data from v4n sanity check notebooks and EDA v2, verified.
CLS tokens only (gram/mean-pooled excluded as pathological/inferior).

Values:
  - S+ parameter count: 22M (HF model config)
  - DINOv3-7B RankMe: 2,634 (full-dataset value)
  - x-axis lower bound 14 (gives visual margin before 22M on log scale)

Data sources:
  - v4n sanity check notebooks, EDA v2
  - v3n_feasibility_metrics_summary.csv (knn1_*, km_*_nmi, map5_*, inp_*)
  - sanity_check_summary_*.json (triplet_accuracy, cophenetic_correlation)
  - EDA_RESULTS_v2/statistics/discriminability_v2.csv (rankme)
  - table_cross_model_scaling_v5.tex (RankMe 2634, S+ 22M confirmed)

Author: Ricardo J. M. Veiga
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for HPC
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

# ============================================================================
# Publication style
# ============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7,
    'legend.framealpha': 0.9,
    'legend.edgecolor': '0.8',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.5,
})

DBL_W = 7.16  # width of a two-column figure (inches)

# ============================================================================
# Model Parameters (x-axis, log scale)
# S+ = 22M (HF model config)
# ============================================================================
PARAMS_M = np.array([22, 86, 304, 632, 6700])  # millions

# ============================================================================
# DATA -- All from v4n sanity checks + EDA v2 (CLS tokens only)
# Sources:
#   v3n_feasibility_metrics_summary.csv (knn1_*, km_*_nmi, map5_*, inp_*)
#   sanity_check_summary_*.json (triplet_accuracy, cophenetic_correlation)
#   discriminability_v2.csv (rankme)
# ============================================================================

# Panel (a): kNN@1 Retrieval Accuracy
KNN1 = {
    'Species': [0.8160, 0.8259, 0.8464, 0.8185, 0.8708],
    'Genus':   [0.8664, 0.8771, 0.8946, 0.8790, 0.9173],
    'Family':  [0.9105, 0.9201, 0.9324, 0.9287, 0.9495],
    'Order':   [0.9171, 0.9257, 0.9371, 0.9346, 0.9533],
}

# Panel (b): K-means NMI at Oracle K
VMEAS = {
    'Genus':        [0.5707, 0.5867, 0.6310, 0.6263, 0.6671],
    'Family':       [0.4500, 0.4801, 0.5457, 0.5778, 0.6083],
    'Order (BR)':   [0.3455, 0.3822, 0.4612, 0.5243, 0.5558],
    'Order (ECoF)': [0.3143, 0.3480, 0.4300, 0.4989, 0.5206],
}

# Panel (c): Hierarchical Structure Quality
# Triplet: sanity JSONs -> triplet_accuracy -> Species (same genus vs diff genus)
# CPCC: sanity JSONs -> cophenetic_correlation -> species_average
# Mean INP: mean(inp_species_genus, inp_genus_family, inp_family_order) from v3n CSV
HIER = {
    'Triplet (Species)': [0.9237, 0.9350, 0.9578, 0.9648, 0.9710],
    'CPCC (Average)':    [0.7680, 0.8090, 0.7651, 0.8237, 0.8624],
    'Mean INP':          [0.6450, 0.6583, 0.6923, 0.7023, 0.7386],
}

# Panel (d): Embedding Space Quality
# RankMe: discriminability_v2.csv CLS rows; 7B set to 2634 (full-dataset,
#         table_cross_model_scaling_v5.tex); 2573 is the subset estimate.
# MAP@5: v3n CSV (map5_species, cls feature)
RANKME = [294, 549, 707, 813, 2634]   # 7B: full-dataset value
MAP5 = [0.8362, 0.8453, 0.8644, 0.8399, 0.8860]

# ============================================================================
# Style configuration
# ============================================================================
LEVEL_STYLES = {
    'Species':       {'color': '#2c5f8a', 'marker': 'o', 'ls': '-'},
    'Genus':         {'color': '#f28e2b', 'marker': 's', 'ls': '--'},
    'Family':        {'color': '#59a14f', 'marker': '^', 'ls': '-.'},
    'Order':         {'color': '#e15759', 'marker': 'D', 'ls': ':'},
    'Order (BR)':    {'color': '#e15759', 'marker': 'D', 'ls': ':'},
    'Order (ECoF)':  {'color': '#b07aa1', 'marker': 'v', 'ls': (0, (3, 1, 1, 1))},
}

HIER_STYLES = {
    'Triplet (Species)': {'color': '#2c5f8a', 'marker': 'o', 'ls': '-'},
    'CPCC (Average)':    {'color': '#e15759', 'marker': 'D', 'ls': ':'},
    'Mean INP':          {'color': '#59a14f', 'marker': '^', 'ls': '-.'},
}

CLR_MAP = '#2c5f8a'
CLR_RANK = '#e15759'


def setup_xaxis(ax):
    """Configure log-scale x-axis with model parameter labels.

    Lower bound set to 14 (gives visual breathing room before 22M on log scale).
    First tick label: 22M.
    """
    ax.set_xscale('log')
    ax.set_xlim(14, 10000)
    ax.set_xticks(PARAMS_M)
    ax.get_xaxis().set_major_formatter(mticker.NullFormatter())
    ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks(PARAMS_M, minor=False)
    ax.set_xticklabels(['22M', '86M', '304M', '632M', '6.7B'], fontsize=7)


def make_figure():
    fig, axes = plt.subplots(2, 2, figsize=(DBL_W, 5.0))

    # ------------------------------------------------------------------
    # Panel (a): kNN@1 Retrieval
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    for name, vals in KNN1.items():
        s = LEVEL_STYLES[name]
        ax.plot(PARAMS_M, np.array(vals) * 100, marker=s['marker'],
                linestyle=s['ls'], color=s['color'], label=name,
                linewidth=1.3, markersize=5, markeredgecolor='white',
                markeredgewidth=0.5)

    # H+ species paradox annotation
    ax.annotate('H+ dip',
                xy=(632, 81.85), xytext=(150, 79.5),
                fontsize=7, color='#2c5f8a', fontstyle='italic',
                arrowprops=dict(arrowstyle='->', color='#2c5f8a',
                                lw=0.8, connectionstyle='arc3,rad=0.3'))

    ax.set_ylabel('kNN@1 Accuracy (%)')
    ax.set_title('(a) Retrieval Accuracy', fontweight='bold')
    ax.legend(loc='lower right', ncol=2)
    ax.set_ylim(78, 97)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(4))
    setup_xaxis(ax)

    # ------------------------------------------------------------------
    # Panel (b): NMI
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    for name, vals in VMEAS.items():
        s = LEVEL_STYLES[name]
        ax.plot(PARAMS_M, vals, marker=s['marker'], linestyle=s['ls'],
                color=s['color'], label=name, linewidth=1.3, markersize=5,
                markeredgecolor='white', markeredgewidth=0.5)

    # Annotate scaling gain for Order (BR)
    gain_pct = (0.5558 - 0.3455) / 0.3455 * 100
    ax.annotate(f'+{gain_pct:.0f}%', xy=(6700, 0.5558), xytext=(6700, 0.63),
                fontsize=6.5, color='#e15759', fontweight='bold', ha='center',
                arrowprops=dict(arrowstyle='->', color='#e15759', lw=0.7))

    ax.set_ylabel('NMI')
    ax.set_title('(b) Clustering Quality at Oracle $K$', fontweight='bold')
    ax.legend(loc='lower right', fontsize=6.5)
    ax.set_ylim(0.28, 0.72)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    setup_xaxis(ax)

    # ------------------------------------------------------------------
    # Panel (c): Hierarchical Structure
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    for name, vals in HIER.items():
        s = HIER_STYLES[name]
        ax.plot(PARAMS_M, vals, marker=s['marker'], linestyle=s['ls'],
                color=s['color'], label=name, linewidth=1.3, markersize=5,
                markeredgecolor='white', markeredgewidth=0.5)

    ax.set_xlabel('Model Parameters')
    ax.set_ylabel('Score')
    ax.set_title('(c) Hierarchical Structure Quality', fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_ylim(0.58, 1.0)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    setup_xaxis(ax)

    # ------------------------------------------------------------------
    # Panel (d): Embedding Space -- dual y-axis
    # RankMe for DINOv3-7B: 2,634 (full-dataset value).
    # ------------------------------------------------------------------
    ax = axes[1, 1]

    # MAP@5 on left y-axis
    line_map, = ax.plot(PARAMS_M, MAP5, marker='o', linestyle='-',
                        color=CLR_MAP, label='MAP@5', linewidth=1.3,
                        markersize=5, markeredgecolor='white',
                        markeredgewidth=0.5)
    ax.set_ylabel('MAP@5', color=CLR_MAP)
    ax.tick_params(axis='y', labelcolor=CLR_MAP)
    ax.set_ylim(0.82, 0.90)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.02))

    # RankMe on right y-axis
    ax2 = ax.twinx()
    line_rm, = ax2.plot(PARAMS_M, RANKME, marker='D', linestyle=':',
                        color=CLR_RANK, label='RankMe', linewidth=1.3,
                        markersize=5, markeredgecolor='white',
                        markeredgewidth=0.5)
    ax2.set_ylabel('RankMe (Effective Rank)', color=CLR_RANK)
    ax2.tick_params(axis='y', labelcolor=CLR_RANK)
    ax2.set_ylim(0, 2900)

    # Annotate 7B RankMe
    ax2.annotate('2,634', xy=(6700, 2634), xytext=(1500, 2550),
                 fontsize=7, color=CLR_RANK, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=CLR_RANK,
                                 lw=0.8, connectionstyle='arc3,rad=-0.2'))

    # Combined legend
    ax.legend(handles=[line_map, line_rm], labels=['MAP@5', 'RankMe'],
              loc='center left')

    ax.set_xlabel('Model Parameters')
    ax.set_title('(d) Embedding Space Utilization', fontweight='bold')
    setup_xaxis(ax)

    plt.tight_layout(h_pad=1.2, w_pad=1.5)
    return fig


if __name__ == '__main__':
    out_dir = '<CRESCO8_ROOT>/manuscript/figures'

    fig = make_figure()

    pdf_path = os.path.join(out_dir, 'figure_cross_model_scaling_v5.pdf')
    png_path = os.path.join(out_dir, 'figure_cross_model_scaling_v5.png')

    fig.savefig(pdf_path, format='pdf')
    fig.savefig(png_path, format='png', dpi=300)
    plt.close(fig)

    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")
    print(f"PDF size: {os.path.getsize(pdf_path) / 1024:.0f} KB")
    print(f"PNG size: {os.path.getsize(png_path) / 1024:.0f} KB")
    print()
    print("Values used:")
    print("  - S+ parameter count: 22M")
    print("  - DINOv3-7B RankMe:   2,634")
