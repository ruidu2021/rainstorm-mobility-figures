"""Shared typography, colours and primitives for rail case graphics."""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


WIDTH = 180
BLUE, RED, ORANGE, GREEN = '#195D94', '#B22233', '#B85513', '#23734C'
GRAY, SHADE = '#777777', '#ededed'
DOT = (0, (1.4, 2.1))
FOCAL = [
    ('Dongjak L4', BLUE, 'o', '-'),
    ('Express Bus Terminal L3', ORANGE, 's', (0, (4, 2))),
    ('Express Bus Terminal L7', GREEN, '^', (0, (1.25, 1.7))),
]


def fmt(value, _=None):
    return f'{value:,.0f}'.replace('-', '−')


def signed(value, decimals=0):
    return f'{value:+,.{decimals}f}'.replace('-', '−')


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), facecolor='white')
    return fig


def axes(fig, x, y, width, height):
    fig_height = fig.get_figheight() * 25.4
    ax = fig.add_axes((x / WIDTH, y / fig_height, width / WIDTH, height / fig_height))
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set(linewidth=.8, color='black')
    ax.tick_params(direction='out', length=2.5, width=.75, pad=3, colors='black')
    return ax


def heading(fig, letter, title, x, y):
    height = fig.get_figheight() * 25.4
    fig.text(x / WIDTH, y / height, letter, fontsize=10, weight='bold', va='center')
    fig.text((x + 5.5) / WIDTH, y / height, title, fontsize=7.9, weight='bold', va='center')


def legend(fig, handles, x, y):
    height = fig.get_figheight() * 25.4
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(x / WIDTH, y / height),
               frameon=False, ncol=len(handles), handlelength=1.65, columnspacing=1.3,
               borderaxespad=0)


def zero(ax, vertical=False):
    line = ax.axvline if vertical else ax.axhline
    line(0, color=GRAY, linewidth=.62, zorder=1)


def time_axis(ax, stop, date_label):
    ticks = np.arange(6, stop + 1, 2)
    ax.set(xlim=(6, stop), xticks=ticks, xticklabels=[f'{h:02}:00' for h in ticks],
           xlabel=f'Local time on {date_label}', ylabel='Entries minus baseline (trips)')
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))


def save(fig, output, name):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f'{name}.pdf')
    fig.savefig(output / f'{name}.png', dpi=600)
    plt.close(fig)
