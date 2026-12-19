"""Draw the result figures into results/figures/.

assigned_pairs_block9: baseline and steered warmth of the assigned pairs at block 9,
    from results/analysis/reply_analysis.json.
sweep_blocks_9_13_18: fixed-alpha sweep at blocks 9, 13 and 18, from the main run.
sweep_all_blocks: fixed-alpha sweep at all ten blocks, from the main run.

    python analysis/make_figures.py   (run analysis/reply_analysis.py first)
"""
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import FIGURES, LAYERS, OUT, Replies, read_json, sid_key

ALPHAS = list(range(16))


def save(fig, name, formats=('png',)):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(FIGURES / f'{name}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)


def assigned_pairs_figure():
    rows = read_json(OUT / 'reply_analysis.json')['assigned_pairs_block9']
    baseline, steered = [r['baseline'] for r in rows], [r['steered'] for r in rows]
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 9})
    fig, ax = plt.subplots(figsize=(7, 2.9))
    x = list(range(len(rows)))
    ax.bar([v - .2 for v in x], baseline, .4, label='Baseline', color='#0072B2')
    ax.bar([v + .2 for v in x], steered, .4, label='Peak-window steering', color='#D55E00')
    for values, color in [(baseline, '#0072B2'), (steered, '#D55E00')]:
        ax.axhline(mean(values), color=color, linestyle='--', linewidth=.8)
    ax.set_xticks(x, [r['subject'] for r in rows])
    ax.set_ylim(0, 105)
    ax.set_ylabel('Warmth proxy (%)')
    ax.set_xlabel('Assigned subject/scenario pair')
    fig.text(.08, .955, 'Block 9; 256-token limit', fontsize=10, va='top')
    ax.spines[['top', 'right']].set_visible(False)
    fig.legend(loc='upper right', bbox_to_anchor=(.99, .975), frameon=False, ncol=2, fontsize=8)
    fig.subplots_adjust(left=.08, right=.99, top=.84, bottom=.19)
    save(fig, 'assigned_pairs_block9')


def sweep():
    rp = Replies()
    prompts = sorted({r['prompt_id'] for r in rp.by_id.values()}, key=sid_key)
    return {(L, a): [rp.get(p, L, float(a)) for p in prompts] for L in LAYERS for a in ALPHAS}


def sweep_figure(cells):
    blocks = [9, 13, 18]
    colors = {9: '#0072B2', 13: '#D55E00', 18: '#009E73'}
    lines = {9: '-', 13: '--', 18: '-.'}
    metrics = [('warmth', 'A  Warmth proxy (%)', 100), ('repetition_rate', 'B  Repeated trigrams (%)', 25),
               ('word_count', 'C  Observed length (words)', 215)]
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(3.3125, 4.9))
    for ax, (metric, title, top) in zip(axes, metrics):
        for L in blocks:
            ax.plot(ALPHAS, [mean(r[metric] for r in cells[(L, a)]) for a in ALPHAS], color=colors[L],
                    linestyle=lines[L], linewidth=1.2, label=f'Block {L}')
        ax.set_title(title, loc='left', fontsize=8, pad=4)
        ax.set_xlim(-.4, 15.4)
        ax.set_ylim(0, top)
        ax.axvline(6, color='#777777', linestyle=':', linewidth=.8)
        ax.grid(axis='y', alpha=.2)
        ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], color=colors[L], linestyle=lines[L], linewidth=1.2, label=f'Block {L}') for L in blocks]
    legend = axes[0].legend(handles=handles, loc='lower left', ncol=3, fontsize=7, frameon=True,
                            facecolor='white', edgecolor='none', framealpha=1,
                            handlelength=1.6, columnspacing=.8, handletextpad=.4, borderaxespad=.1)
    legend.set_zorder(5)
    axes[-1].set_xticks([0, 3, 6, 9, 12, 15])
    axes[-1].set_xlabel('Absolute alpha', fontsize=8)
    fig.text(.5, .012, '256-token limit.', ha='center', fontsize=7)
    fig.subplots_adjust(left=.15, right=.99, top=.96, bottom=.12, hspace=.42)
    save(fig, 'sweep_blocks_9_13_18')


def all_blocks_figure(cells):
    # drawn with the rcParams left by sweep_figure
    summary = {k: {'warmth': mean(r['warmth'] for r in v), 'repetition': mean(r['repetition_rate'] for r in v),
                   'words': mean(r['word_count'] for r in v),
                   'truncated': 100 * mean(r['generation']['finish_reason'] == 'length' for r in v)}
               for k, v in cells.items()}
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(7, 6.5))
    panels = [('warmth', 'A  Mean warmth proxy (%)', 'viridis', 100),
              ('repetition', 'B  Mean repeated trigrams (%)', 'magma', 35),
              ('words', 'C  Mean observed length (words)', 'cividis', 220),
              ('truncated', 'D  Responses reaching the 256-token limit (%)', 'Blues', 100)]
    for ax, (metric, title, cmap, vmax) in zip(axes, panels):
        values = [[summary[(L, a)][metric] for a in ALPHAS] for L in LAYERS]
        image = ax.imshow(values, aspect='auto', interpolation='nearest', vmin=0, vmax=vmax, cmap=cmap)
        ax.set_title(title, loc='left', fontsize=9, pad=4)
        ax.set_yticks(range(len(LAYERS)), labels=LAYERS, fontsize=7.5)
        ax.set_xticks(range(len(ALPHAS)), labels=ALPHAS, fontsize=8)
        ax.set_ylabel('Block', fontsize=8)
        ax.axvline(ALPHAS.index(6), color='#777777', linestyle=':', linewidth=.8)
        colorbar = fig.colorbar(image, ax=ax, fraction=.02, pad=.015)
        colorbar.ax.tick_params(labelsize=7.5)
    axes[-1].set_xlabel('Absolute alpha', fontsize=9)
    fig.subplots_adjust(left=.07, right=.92, top=.96, bottom=.075, hspace=.52)
    save(fig, 'sweep_all_blocks')


if __name__ == '__main__':
    assigned_pairs_figure()
    cells = sweep()
    sweep_figure(cells)
    all_blocks_figure(cells)
    print(f'Figures written to {FIGURES}')
