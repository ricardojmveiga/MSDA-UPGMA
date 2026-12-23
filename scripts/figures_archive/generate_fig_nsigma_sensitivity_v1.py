"""
generate_fig_nsigma_sensitivity_v1.py
--------------------------------------
Publication-quality figure: n_sigma sensitivity analysis for MSDA v10.
Dual-panel figure for the supplementary material.

Left panel  (a): GO rate (%) vs n_sigma - bar chart with highlight at n_sigma=5.
Right panel (b): Median K-estimation error (%) vs n_sigma - three lines
                 (Order, Family, Genus) with 20% GO threshold.

Data source:
  <HPC_SCRATCH>/C5_EVALUATION/00_embeddings/
  msda_results/nsigma_sensitivity_sweep_v2.json

Outputs:
  <CRESCO8_ROOT>/manuscript/figures/fig_nsigma_sensitivity_v1.pdf
  <CRESCO8_ROOT>/manuscript/figures/fig_nsigma_sensitivity_v1.png

Author: Ricardo J. M. Veiga (NOVA-LINCS @ University of Algarve)
"""

import json
import numpy as np

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for HPC
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# === C5-AutoHier / MSDA Publication Style ===
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.grid': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
})

# width of a two-column figure
DOUBLE_COL_WIDTH = 7.16   # inches
FIG_HEIGHT = 2.5          # inches

# ---------------------------------------------------------------------------
# Color palette (consistent with existing C5-AutoHier figures)
# ---------------------------------------------------------------------------
COLORS = {
    'c5_autohier':  '#2166AC',   # Strong blue - primary / GO bars (default)
    'highlight':    '#B2182B',   # Red - n_sigma=5 (100% GO) highlight bar
    'neutral':      '#999999',   # Gray - reference lines / background bars
    'order':        '#1B4F72',   # Dark blue - Order error line
    'family':       '#4393C3',   # Medium blue - Family error line
    'genus':        '#92C5DE',   # Light blue - Genus error line
    'threshold':    '#888888',   # Mid-gray dashed threshold line
    'near_opt':     '#CCCCCC',   # Light gray - near-optimal bar fill (n_sigma 4,6)
}

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
JSON_PATH = (
    '<HPC_SCRATCH>/C5_EVALUATION/'
    '00_embeddings/msda_results/nsigma_sensitivity_sweep_v2.json'
)

with open(JSON_PATH, 'r') as fh:
    data = json.load(fh)

n_sigma_vals = data['n_sigma_values']          # [2.0, 3.0, ..., 8.0]
results      = data['results']
n_seeds      = data['n_seeds']                 # 25
go_threshold = data['go_threshold']            # 0.2 (20% error threshold)

# Build arrays in n_sigma order
go_rates     = []   # as percentage
err_order    = []
err_family   = []
err_genus    = []

for ns in n_sigma_vals:
    key = str(float(ns))
    r   = results[key]
    go_rates.append(r['go_rate'] * 100.0)
    err_order.append(r['median_errors']['order'])
    err_family.append(r['median_errors']['family'])
    err_genus.append(r['median_errors']['genus'])

go_rates  = np.array(go_rates)
err_order = np.array(err_order)
err_family= np.array(err_family)
err_genus = np.array(err_genus)

x         = np.array(n_sigma_vals)            # [2, 3, 4, 5, 6, 7, 8]
n_sigma_labels = [str(int(v)) for v in n_sigma_vals]

# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(
    1, 2,
    figsize=(DOUBLE_COL_WIDTH, FIG_HEIGHT),
    constrained_layout=True,
)

ax_go, ax_err = axes

# -----------------------------------------------------------------------
# Panel (a) - GO rate bar chart
# -----------------------------------------------------------------------
# Color each bar: red = 100% (n_sigma=5), near-optimal gray = 96% (4,6),
# blue = all others with GO > 0, light gray = 0%
bar_colors = []
bar_edge   = []
for i, (ns, gr) in enumerate(zip(n_sigma_vals, go_rates)):
    if gr == 100.0:
        bar_colors.append(COLORS['highlight'])
        bar_edge.append(COLORS['highlight'])
    elif gr >= 96.0:
        bar_colors.append(COLORS['c5_autohier'])
        bar_edge.append(COLORS['c5_autohier'])
    elif gr > 0.0:
        bar_colors.append(COLORS['neutral'])
        bar_edge.append(COLORS['neutral'])
    else:
        bar_colors.append('#DDDDDD')
        bar_edge.append('#BBBBBB')

bar_positions = np.arange(len(n_sigma_vals))
bars = ax_go.bar(
    bar_positions,
    go_rates,
    color=bar_colors,
    edgecolor=bar_edge,
    linewidth=0.6,
    width=0.65,
    zorder=3,
)

# Near-optimal 96% dashed reference line
ax_go.axhline(
    96, color=COLORS['threshold'], linewidth=0.9,
    linestyle='--', zorder=2,
    label='96% (near-optimal)',
)

# Annotate the 100% bar with its value
idx_best = int(np.argmax(go_rates))
ax_go.text(
    bar_positions[idx_best],
    go_rates[idx_best] + 1.5,
    '100%',
    ha='center', va='bottom',
    fontsize=7.5, fontweight='bold',
    color=COLORS['highlight'],
)

# Axis formatting
ax_go.set_xticks(bar_positions)
ax_go.set_xticklabels(n_sigma_labels)
ax_go.set_xlabel(r'$n_\sigma$')
ax_go.set_ylabel('GO rate (%)')
ax_go.set_ylim(0, 112)
ax_go.yaxis.set_major_locator(ticker.MultipleLocator(20))
ax_go.yaxis.set_minor_locator(ticker.MultipleLocator(10))

# Legend for reference line - placed inside top-left
ax_go.legend(
    loc='upper left',
    frameon=False,
    handlelength=1.6,
    fontsize=7.5,
)

# GO threshold annotation - small note at bottom right
ax_go.annotate(
    'GO: all errors $<$20%',
    xy=(0.97, 0.04),
    xycoords='axes fraction',
    ha='right', va='bottom',
    fontsize=7,
    color='#555555',
)

# Panel label
ax_go.set_title(r'$\mathbf{(a)}$', loc='left', fontweight='bold', pad=4)

# -----------------------------------------------------------------------
# Panel (b) - Median K-estimation error lines
# -----------------------------------------------------------------------
marker_order  = 'o'
marker_family = 's'
marker_genus  = '^'

ax_err.plot(
    x, err_order,
    color=COLORS['order'],
    marker=marker_order,
    markersize=4.5,
    linewidth=1.5,
    label='Order',
    zorder=4,
)
ax_err.plot(
    x, err_family,
    color=COLORS['family'],
    marker=marker_family,
    markersize=4.5,
    linewidth=1.5,
    label='Family',
    zorder=4,
)
ax_err.plot(
    x, err_genus,
    color=COLORS['genus'],
    marker=marker_genus,
    markersize=4.5,
    linewidth=1.5,
    label='Genus',
    zorder=4,
)

# 20% GO threshold
ax_err.axhline(
    20.0, color=COLORS['threshold'], linewidth=0.9,
    linestyle='--', zorder=2, label='20% GO threshold',
)

# Vertical guide for n_sigma=5 optimum
ax_err.axvline(
    5.0, color=COLORS['highlight'], linewidth=0.8,
    linestyle=':', alpha=0.7, zorder=2,
)
ax_err.text(
    5.12, 30.5,
    r'$n_\sigma{=}5$',
    ha='left', va='center',
    fontsize=7.5,
    color=COLORS['highlight'],
)

# Axis formatting
ax_err.set_xticks(x)
ax_err.set_xticklabels(n_sigma_labels)
ax_err.set_xlabel(r'$n_\sigma$')
ax_err.set_ylabel('Median error (%)')
ax_err.set_ylim(0, 40)
ax_err.yaxis.set_major_locator(ticker.MultipleLocator(10))
ax_err.yaxis.set_minor_locator(ticker.MultipleLocator(5))

ax_err.legend(
    loc='upper left',
    frameon=False,
    handlelength=1.6,
    fontsize=7.5,
)

# Panel label
ax_err.set_title(r'$\mathbf{(b)}$', loc='left', fontweight='bold', pad=4)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
OUTPUT_BASE = '<CRESCO8_ROOT>/manuscript/figures/fig_nsigma_sensitivity_v1'
fig.savefig(f'{OUTPUT_BASE}.pdf', format='pdf')
fig.savefig(f'{OUTPUT_BASE}.png', format='png')
plt.close(fig)

print(f"Saved: {OUTPUT_BASE}.pdf")
print(f"Saved: {OUTPUT_BASE}.png")
print("Done.")
