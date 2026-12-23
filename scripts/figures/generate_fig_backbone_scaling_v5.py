#!/usr/bin/env python3
"""
generate_fig_backbone_scaling_v5.py - Legend moved to lower-right corner.
Only change from v4: loc='upper left' → loc='lower right'
"""

import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = (
    '<CRESCO8_ROOT>/PFS/ltmp/C5_EVALUATION/'
    'metrics/results/parameter_matched_comparison/'
    'parameter_matched_comparison_summary_v2.csv'
)
OUTPUT_BASE = (
    '<CRESCO8_ROOT>/manuscript/figures/fig_backbone_scaling_v5'
)

records = {}
with open(CSV_PATH, newline='') as fh:
    reader = csv.DictReader(fh)
    for row in reader:
        key = (row['Model'], row['Level'])
        records[key] = {'NMI_mean': float(row['NMI_mean']), 'NMI_std': float(row['NMI_std'])}

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 7,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 8,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
})

SINGLE_COL = 3.5
LEVEL_COLORS = {'order': '#2166AC', 'family': '#4393C3', 'genus': '#74ADD1', 'species': '#ABD9E9'}
LEVEL_LABELS = {'order': 'Order', 'family': 'Family', 'genus': 'Genus', 'species': 'Species'}

DINOV3_FAMILY = [
    ('DINOv3-Base', 87e6), ('DINOv3-Large', 304e6), ('DINOv3-7B', 6700e6),
]
DINOV2G = ('DINOv2-g/14', 1100e6)
BIOCLIP2 = ('BioCLIP2', 304e6)
LEVELS = ['order', 'family', 'genus', 'species']
TICK_ENTRIES = [
    (87e6, 'DINOv3-B\n(87M)'), (304e6, 'DINOv3-L\n(304M)'),
    (1100e6, 'DINOv2-g\n(1.1B)'), (6700e6, 'DINOv3-7B\n(6.7B)'),
]

fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.80))

for yg in np.arange(0.35, 0.75, 0.05):
    ax.axhline(yg, color='#E0E0E0', linewidth=0.4, zorder=0)

rightmost_nmi = {}
for level in LEVELS:
    color = LEVEL_COLORS[level]
    xv, ymeans = [], []
    for model_key, param_num in DINOV3_FAMILY:
        key = (model_key, level)
        if key in records:
            xv.append(param_num)
            ymeans.append(records[key]['NMI_mean'])
    if xv:
        ax.plot(xv, ymeans, '-o', color=color, markerfacecolor=color,
                markeredgecolor='white', markeredgewidth=0.5, markersize=4.5, linewidth=1.6, zorder=3)
        rightmost_nmi[level] = ymeans[-1]

    key_v2 = (DINOV2G[0], level)
    if key_v2 in records:
        ax.plot([DINOV2G[1]], [records[key_v2]['NMI_mean']], 'D', color=color,
                markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.0, markersize=4.5, zorder=3)

    key_bc = (BIOCLIP2[0], level)
    if key_bc in records:
        ax.plot([BIOCLIP2[1]], [records[key_bc]['NMI_mean']], '*', color=color,
                markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.5, markersize=9, zorder=4)

ax.axvline(304e6, color='#DC143C', linewidth=0.6, linestyle=':', alpha=0.45, zorder=1)
ax.annotate('supervised\n(BioCLIP-2)', xy=(304e6, 0.73), xytext=(304e6 * 1.6, 0.73),
            fontsize=5.5, fontstyle='italic', color='#DC143C', ha='left', va='center',
            arrowprops=dict(arrowstyle='-', color='#DC143C', linewidth=0.5), zorder=6)

for level in LEVELS:
    if level in rightmost_nmi:
        ax.annotate(LEVEL_LABELS[level], xy=(6700e6, rightmost_nmi[level]),
                    xytext=(8500e6, rightmost_nmi[level]), fontsize=7, fontweight='bold',
                    color=LEVEL_COLORS[level], ha='left', va='center', zorder=5)

ax.set_xscale('log')
ax.set_xlim(50e6, 2.0e10)
ax.set_ylim(0.35, 0.75)
ax.set_xticks([t[0] for t in TICK_ENTRIES])
ax.set_xticklabels([t[1] for t in TICK_ENTRIES], fontsize=7.0, linespacing=1.3)
ax.tick_params(axis='x', which='minor', bottom=False)
ax.tick_params(axis='x', which='major', pad=5)
ax.set_xlabel('Model (parameters)', labelpad=4)
ax.set_ylabel('NMI', labelpad=3)

marker_handles = [
    plt.Line2D([0], [0], color='#555', marker='o', markersize=4, markerfacecolor='#555',
               markeredgecolor='white', markeredgewidth=0.5, linewidth=1.4, label='DINOv3 (SSL)'),
    plt.Line2D([0], [0], color='#555', marker='D', markersize=4, markerfacecolor='white',
               markeredgecolor='#555', markeredgewidth=1.0, linestyle='None', label='DINOv2-g/14 (SSL)'),
    plt.Line2D([0], [0], color='#555', marker='*', markersize=7, markerfacecolor='#555',
               markeredgecolor='white', markeredgewidth=0.4, linestyle='None', label='BioCLIP-2 (sup.)'),
]

ax.legend(
    handles=marker_handles,
    loc='lower right',
    frameon=True, facecolor='white', edgecolor='#CCCCCC',
    fontsize=6, ncol=1, handlelength=1.5, handletextpad=0.4, borderpad=0.4,
)

plt.tight_layout()
fig.savefig(OUTPUT_BASE + '.pdf', format='pdf')
fig.savefig(OUTPUT_BASE + '.png', format='png')
plt.close(fig)
print(f'Saved: {OUTPUT_BASE}.pdf')
print(f'Saved: {OUTPUT_BASE}.png')
