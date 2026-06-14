"""Generate all 4 paper figures from evaluation results."""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

# Colorblind-safe palette (Wong 2011)
BLUE   = '#0072B2'
ORANGE = '#E69F00'
GRAY   = '#999999'
VERMILLION = '#D55E00'
SKY    = '#56B4E9'
GREEN  = '#009E73'

FIGURE_DIR = '/opt/data/projects/mlrc-drift-reproduction/figures'

FONT_SIZE_TITLE  = 13
FONT_SIZE_LABELS = 11
FONT_SIZE_TICK   = 10
FONT_SIZE_ANNOT  = 9

matplotlib.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': FONT_SIZE_TICK,
    'axes.titlesize': FONT_SIZE_TITLE,
    'axes.labelsize': FONT_SIZE_LABELS,
    'xtick.labelsize': FONT_SIZE_TICK,
    'ytick.labelsize': FONT_SIZE_TICK,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})


def load_data():
    with open('/opt/data/projects/mlrc-drift-reproduction/results/bare_2507_1000_eval.json') as f:
        bare = json.load(f)
    with open('/opt/data/projects/mlrc-drift-reproduction/results/drift_2507_1000_eval.json') as f:
        drift = json.load(f)
    with open('/opt/data/projects/mlrc-drift-reproduction/results/statistics_data.json') as f:
        stats = json.load(f)
    return bare, drift, stats


def fig1_f1_gap_distribution(bare, drift, stats):
    """Histogram of per-instance ΔF1 (DRIFT − Bare)."""
    bare_items  = {item['case_id']: item for item in bare['items']}
    drift_items = {item['case_id']: item for item in drift['items']}

    deltas = []
    for cid, bi in bare_items.items():
        if cid in drift_items:
            deltas.append(drift_items[cid]['f1'] - bi['f1'])
    deltas = np.array(deltas)

    mean_delta = float(stats['overall']['mean_delta'])  # 0.2989

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Histogram with distinct bars
    counts, bins, patches = ax.hist(
        deltas, bins=40, color=BLUE, edgecolor='white',
        linewidth=0.5, alpha=0.85, zorder=2
    )

    # Colour the negative-delta bars differently to show distribution
    for patch, left_edge in zip(patches, bins[:-1]):
        if left_edge < 0:
            patch.set_facecolor(GRAY)
            patch.set_alpha(0.75)

    ax.axvline(mean_delta, color=VERMILLION, linewidth=2.0, linestyle='--',
               label=f'Mean Δ = +{mean_delta*100:.1f}pp', zorder=3)

    ax.set_xlabel('Per-Instance ΔF1 (DRIFT − Bare)', fontsize=FONT_SIZE_LABELS)
    ax.set_ylabel('Number of Instances', fontsize=FONT_SIZE_LABELS)
    ax.set_title('Distribution of Per-Instance F1 Improvement\n(DRIFT vs. Bare, n = 1,000)', fontsize=FONT_SIZE_TITLE)

    # Annotate tie/win fractions
    n_neg  = int((deltas < 0).sum())
    n_zero = int((deltas == 0).sum())
    n_pos  = int((deltas > 0).sum())
    ax.text(0.97, 0.97,
            f'DRIFT wins: {n_pos} ({n_pos/len(deltas)*100:.1f}%)\n'
            f'Ties: {n_zero} ({n_zero/len(deltas)*100:.1f}%)\n'
            f'Bare wins: {n_neg} ({n_neg/len(deltas)*100:.1f}%)',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=FONT_SIZE_ANNOT,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#cccccc', alpha=0.9))

    ax.legend(fontsize=FONT_SIZE_ANNOT, framealpha=0.9)
    ax.set_xlim(-0.55, 1.05)

    # Light legend for bar colours
    blue_patch = mpatches.Patch(color=BLUE, alpha=0.85, label='DRIFT > Bare')
    gray_patch = mpatches.Patch(color=GRAY, alpha=0.75, label='Bare ≥ DRIFT')
    ax.legend(handles=[blue_patch, gray_patch,
                        plt.Line2D([0], [0], color=VERMILLION, linewidth=2, linestyle='--',
                                   label=f'Mean = +{mean_delta*100:.1f}pp')],
              fontsize=FONT_SIZE_ANNOT, framealpha=0.9, loc='upper left')

    path = f'{FIGURE_DIR}/fig1_f1_gap_distribution.png'
    fig.savefig(path)
    plt.close(fig)
    print(f'Saved: {path}')
    return path


def fig2_f1_by_goldcount(bare, drift):
    """Paired bar chart: Bare vs DRIFT F1 for each gold_count (1–8)."""
    # Build per-gold_count stats from raw items
    bare_by_gc  = defaultdict(list)
    drift_by_gc = defaultdict(list)

    bare_map  = {item['case_id']: item for item in bare['items']}
    drift_map = {item['case_id']: item for item in drift['items']}

    for cid, bi in bare_map.items():
        gc = bi['gold_count']
        if gc <= 8:
            bare_by_gc[gc].append(bi['f1'])
            if cid in drift_map:
                drift_by_gc[gc].append(drift_map[cid]['f1'])

    gold_counts = sorted(bare_by_gc.keys())  # 1..8

    bare_means  = np.array([np.mean(bare_by_gc[gc])  for gc in gold_counts])
    drift_means = np.array([np.mean(drift_by_gc[gc]) for gc in gold_counts])
    ns          = [len(bare_by_gc[gc]) for gc in gold_counts]

    x = np.arange(len(gold_counts))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 5))

    bars_bare  = ax.bar(x - width/2, bare_means * 100,  width, color=GRAY,  label='Bare',  alpha=0.85, zorder=2)
    bars_drift = ax.bar(x + width/2, drift_means * 100, width, color=BLUE, label='DRIFT', alpha=0.90, zorder=2)

    # Annotate each pair with gap and n
    for i, (gc, bm, dm, n) in enumerate(zip(gold_counts, bare_means, drift_means, ns)):
        gap = (dm - bm) * 100
        ax.text(i, dm * 100 + 1.5, f'+{gap:.1f}pp', ha='center', va='bottom',
                fontsize=7.5, color=VERMILLION, fontweight='bold')
        ax.text(i, -4.5, f'n={n}', ha='center', va='top', fontsize=7, color='#444444')

    ax.set_xticks(x)
    ax.set_xticklabels([f'gc={gc}' for gc in gold_counts], fontsize=FONT_SIZE_TICK)
    ax.set_xlabel('Gold Error Span Count (Structural Complexity Proxy)', fontsize=FONT_SIZE_LABELS)
    ax.set_ylabel('Macro F1 (%)', fontsize=FONT_SIZE_LABELS)
    ax.set_title('Macro F1 by Gold Span Count\n(Bare vs. DRIFT, Qwen3-235B-a22b-2507)', fontsize=FONT_SIZE_TITLE)
    ax.set_ylim(-7, 70)
    ax.legend(fontsize=FONT_SIZE_ANNOT, framealpha=0.9)
    ax.axhline(0, color='black', linewidth=0.8, zorder=1)

    path = f'{FIGURE_DIR}/fig2_f1_by_goldcount.png'
    fig.savefig(path)
    plt.close(fig)
    print(f'Saved: {path}')
    return path


def fig3_empty_predictions():
    """Horizontal bar chart: empty prediction rate and zero-F1 rate, Bare vs DRIFT."""
    metrics = ['Empty Predictions\n(pred_count = 0)', 'Zero-F1 Instances\n(F1 = 0.0)']
    bare_vals  = [49.8, 67.0]
    drift_vals = [ 0.5, 20.0]

    fig, ax = plt.subplots(figsize=(8, 4))

    y = np.array([1.0, 0.0])  # two metrics, top to bottom
    height = 0.32

    hbars_bare  = ax.barh(y + height/2, bare_vals,  height, color=GRAY,  alpha=0.85,
                           label='Bare',  zorder=2)
    hbars_drift = ax.barh(y - height/2, drift_vals, height, color=BLUE, alpha=0.90,
                           label='DRIFT', zorder=2)

    # Value labels
    for bar, val in zip(hbars_bare, bare_vals):
        ax.text(val + 0.8, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', ha='left', fontsize=FONT_SIZE_LABELS,
                fontweight='bold', color='#333333')

    for bar, val in zip(hbars_drift, drift_vals):
        ax.text(val + 0.8, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', ha='left', fontsize=FONT_SIZE_LABELS,
                fontweight='bold', color=BLUE)

    # Reduction annotations
    reductions = [(49.8 - 0.5), (67.0 - 20.0)]
    for i, (ypos, red) in enumerate(zip(y, reductions)):
        ax.annotate(f'−{red:.1f}pp', xy=(bare_vals[i], ypos + height/2),
                    xytext=(55, ypos + height/2 + 0.12),
                    fontsize=FONT_SIZE_ANNOT, color=VERMILLION, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=VERMILLION, lw=1.2))

    ax.set_yticks(y)
    ax.set_yticklabels(metrics, fontsize=FONT_SIZE_LABELS)
    ax.set_xlabel('Rate (%)', fontsize=FONT_SIZE_LABELS)
    ax.set_title('Prediction Failure Rates: Bare vs. DRIFT\n(n = 1,000, Qwen3-235B-a22b-2507)',
                 fontsize=FONT_SIZE_TITLE)
    ax.set_xlim(0, 85)
    ax.legend(fontsize=FONT_SIZE_ANNOT, framealpha=0.9, loc='lower right')
    ax.set_ylim(-0.55, 1.55)

    path = f'{FIGURE_DIR}/fig3_empty_predictions.png'
    fig.savefig(path)
    plt.close(fig)
    print(f'Saved: {path}')
    return path


def fig4_pairwise_outcomes(stats):
    """Stacked horizontal bar showing DRIFT wins / Ties / Bare wins."""
    wins_drift = stats['overall']['wins_drift']   # 617
    ties       = stats['overall']['ties']          # 289
    wins_bare  = stats['overall']['wins_bare']     # 94
    total      = wins_drift + ties + wins_bare     # 1000

    pct_drift = wins_drift / total * 100
    pct_tie   = ties       / total * 100
    pct_bare  = wins_bare  / total * 100

    fig, ax = plt.subplots(figsize=(8, 3))

    ax.barh(0, pct_drift,                   height=0.6, color=BLUE,  label=f'DRIFT wins  ({wins_drift}, {pct_drift:.1f}%)', zorder=2)
    ax.barh(0, pct_tie,   left=pct_drift,   height=0.6, color=GRAY,  label=f'Tie  ({ties}, {pct_tie:.1f}%)',    zorder=2)
    ax.barh(0, pct_bare,  left=pct_drift + pct_tie, height=0.6, color=ORANGE,
            label=f'Bare wins  ({wins_bare}, {pct_bare:.1f}%)', zorder=2)

    # Center labels
    def center_label(left, width, text, min_width=6):
        if width >= min_width:
            ax.text(left + width/2, 0, text, ha='center', va='center',
                    fontsize=FONT_SIZE_LABELS, fontweight='bold', color='white')

    center_label(0,                   pct_drift, f'{pct_drift:.1f}%', min_width=8)
    center_label(pct_drift,           pct_tie,   f'{pct_tie:.1f}%',   min_width=8)
    center_label(pct_drift + pct_tie, pct_bare,  f'{pct_bare:.1f}%',  min_width=6)

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xlabel('Percentage of Instances (%)', fontsize=FONT_SIZE_LABELS)
    ax.set_title('Pairwise Per-Instance Outcomes: DRIFT vs. Bare\n'
                 f'(n = {total}: DRIFT wins {wins_drift} | Ties {ties} | Bare wins {wins_bare})',
                 fontsize=FONT_SIZE_TITLE)
    ax.legend(fontsize=FONT_SIZE_ANNOT, framealpha=0.9,
              loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3)

    path = f'{FIGURE_DIR}/fig4_pairwise_outcomes.png'
    fig.savefig(path)
    plt.close(fig)
    print(f'Saved: {path}')
    return path


if __name__ == '__main__':
    bare, drift, stats = load_data()
    fig1_f1_gap_distribution(bare, drift, stats)
    fig2_f1_by_goldcount(bare, drift)
    fig3_empty_predictions()
    fig4_pairwise_outcomes(stats)
    print('All figures generated.')
