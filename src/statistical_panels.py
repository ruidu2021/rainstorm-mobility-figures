from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


PERIODS = ['2023-24 development', '2025 holdout']
YEAR_LABELS = ['2023–2024', '2025']
YEAR_COLORS = ['#195D94', '#B22233']
BAR_COLORS = ['#83B9D9', '#E67579']
YEAR_MARKERS = ['o', 's']
CASES = [
    ('P25', 'Guangfozhao', '#B85513', '^', '-'),
    ('Y25', 'Co-may rail', '#23734C', 'D', (0, (3, 1.65))),
]
DEFINITIONS = ['main', 'strict']
MEASURES = ['weighted_coverage', 'equal_destination_coverage']
WIDTH, HEIGHT = 180, 134  # millimetres
BLACK = '#000000'


def by_period(table, filters):
    rows = table.query(filters).set_index('period')
    assert rows.index.is_unique and set(rows.index) == set(PERIODS)
    return rows.loc[PERIODS]


def load_tables(tables):
    joint = by_period(pd.read_csv(tables / 'figure_1a_joint_rates.csv'), 'definition == "main"')
    buffer = by_period(pd.read_csv(tables / 'figure_1b_fixed_mix.csv'),
                       'definition == "main" and metric == "allocation_offset"')
    decomposition = pd.read_csv(tables / 'figure_1b_decomposition.csv')
    coverage = pd.read_csv(tables / 'figure_1cd_coverage.csv')
    assert (joint.estimate * 100).round(1).tolist() == [30.2, 31.2]
    assert (buffer.estimate * 100).round(2).tolist() == [.47, .49]
    assert joint.processes.tolist() == buffer.n_processes.tolist() == [250, 153]
    pieces = decomposition.pivot(index='period', columns='outcome', values='estimate')
    assert np.allclose(pieces['volume'] + pieces['mix'], pieces['total'], rtol=0, atol=1e-12)
    for df in [joint, buffer, decomposition, coverage]:
        assert df.low.le(df.estimate).all() and df.estimate.le(df.high).all()
    return joint, buffer, decomposition, coverage


def axis(fig, x, y, width, height):
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT))
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['bottom', 'left']:
        ax.spines[side].set(linewidth=.8, color=BLACK)
    ax.tick_params(direction='out', length=2.5, width=.75, pad=3, colors=BLACK)
    return ax


def heading(fig, x, y, letter, title):
    fig.text(x / WIDTH, y / HEIGHT, letter, weight='bold', size=10, va='center')
    fig.text((x + 5.5) / WIDTH, y / HEIGHT, title, weight='bold', size=7.6, va='center')


def bars(ax, data, labels, ylabel, ticks, upper, decimals, suffix):
    estimate, low, high = (data[col].to_numpy() * 100 for col in ['estimate', 'low', 'high'])
    x = np.arange(2)
    ax.bar(x, estimate, width=.54, color=BAR_COLORS, edgecolor=BLACK, linewidth=.6, zorder=2)
    ax.errorbar(x, estimate, yerr=[estimate - low, high - estimate], fmt='none',
                capsize=2.8, capthick=.75, elinewidth=.8, color=BLACK, zorder=3)
    for j, (point, top) in enumerate(zip(estimate, high, strict=True)):
        ax.annotate(f'{point:.{decimals}f}{suffix}', (j, top), xytext=(0, 4),
                    textcoords='offset points', ha='center', va='bottom', size=7.3, weight='bold')
    ax.set(xlim=(-.55, 1.55), ylim=(0, upper), xticks=x, xticklabels=labels, yticks=ticks, ylabel=ylabel)


def number_tick(x, _):
    return f'{x:g}'.replace('-', '−')


def zero_line(ax, vertical=True):
    reference = ax.axvline if vertical else ax.axhline
    reference(0, color='#555555', linewidth=.58, linestyle=(0, (3, 2.2)), zorder=1)


def forest(ax, pairs, labels, factor, limits, ticks, xlabel):
    zero_line(ax)
    for row, pair in enumerate(pairs):
        for series, (point, color, marker, shift) in enumerate(zip(
                pair.itertuples(), YEAR_COLORS, YEAR_MARKERS, [-.17, .17], strict=True)):
            ax.errorbar(point.estimate * factor, row + shift,
                        xerr=[[factor * (point.estimate - point.low)],
                              [factor * (point.high - point.estimate)]],
                        fmt=marker, ms=3.8, mfc='white' if series == 0 else color, mec=color,
                        mew=.85, color=color, elinewidth=1, capsize=2.0, capthick=.75, zorder=3)
    ax.set(xlim=limits, xticks=ticks, yticks=np.arange(len(labels)), yticklabels=labels,
           ylim=(len(labels) - .42, -.58), xlabel=xlabel)
    ax.xaxis.set_major_formatter(FuncFormatter(number_tick))
    for label in ax.get_yticklabels():
        label.set_linespacing(1.08)
