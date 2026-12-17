import argparse
from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


WIDTH, HEIGHT = 180, 121  # millimetres
GRAY_WINDOW = '#ebebeb'
BLACK = '#000000'
REVERSE = (0, (3.15, 2.15))
REOPENING = (0, (1.35, 2.15))
# Colours identify city pairs, while stroke and marker styles encode direction and rainfall.
ROAD = [(4, '#195D94'), (5, '#B85513')]
RAIL = [(10, '#195D94'), (11, '#B22233'), (12, '#23734C'), (13, '#72518D')]


def load_data(archive):
    database = archive / 'transport_operations.sqlite'
    with sqlite3.connect(f'{database.as_uri()}?mode=ro', uri=True) as db:
        pairs = pd.read_sql_query('SELECT * FROM od_candidates', db).set_index('candidate_id')
    observations = pd.read_csv(archive / 'od_candidate_days.csv', parse_dates=['date'])
    ids = [key for key, _ in ROAD + RAIL]
    obs = observations[observations.candidate_id.isin(ids)].copy()
    assert len(obs) == 116 and obs.observed.eq(1).all()
    assert not obs.duplicated(['candidate_id', 'origin', 'destination', 'date']).any()
    assert obs.normal_index.gt(0).all()
    np.testing.assert_allclose(obs['pct_change'], 100 * (obs.flow_index / obs.normal_index - 1), atol=1e-10)
    low = obs.destination_rain_mm.lt(25) & obs.destination_peak_mm.lt(12)
    assert low.equals(obs.destination_low_rain.astype(bool)) and low.sum() == 87
    road = obs.query('event_id == "P25" and 1 <= event_day <= 5')
    assert len(road) == 20 and round(road['pct_change'].median(), 2) == -7.95
    assert round(road.loc[road.destination_low_rain.eq(1), 'pct_change'].median(), 2) == -3.76
    rail = obs.query('candidate_id in [10, 11, 12] and event_day == 0')
    assert len(rail) == 6 and rail['pct_change'].between(-28, -21).all()
    return obs, pairs.loc[ids]


def fmt_tick(x, _):
    return f'{x:g}'.replace('-', '−')


def facet(fig, x, y, width, obs, pair, color, left, first_date, last_day, ticks, window, reopening):
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, 28.5 / HEIGHT))
    ax.set_title(pair.city_pair, size=7.2, pad=5)
    ax.axvspan(*window, color=GRAY_WINDOW, linewidth=0, zorder=0)
    ax.axhline(0, color='#6e6e6e', linewidth=.65, zorder=1)
    ax.axvline(reopening, color='#444444', linewidth=.8, linestyle=REOPENING, zorder=2)
    for (source, target), style in [((pair.city_a, pair.city_b), '-'), ((pair.city_b, pair.city_a), REVERSE)]:
        path = obs.loc[obs.origin.eq(source) & obs.destination.eq(target)].sort_values('event_day')
        assert path.event_day.tolist() == list(range(-3, last_day + 1))
        assert path.event_day.equals((path.date - pd.Timestamp(first_date)).dt.days)
        ax.plot(path.event_day, path['pct_change'], color=color, linestyle=style, linewidth=1.12, zorder=3)
        ax.scatter(path.event_day, path['pct_change'], s=8.7, linewidths=.65,
                   edgecolors=color, facecolors=np.where(path.destination_low_rain.eq(1), 'white', color),
                   zorder=4)

    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set(linewidth=.8, color=BLACK)
    ax.tick_params(direction='out', length=2.5, width=.75, pad=3, colors=BLACK, labelleft=left)
    ax.set(xlim=(-3.45, last_day + .45), xticks=ticks,
           ylim=(-32.5, 32.5), yticks=[-30, -15, 0, 15, 30])
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_tick))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
    if left:
        ax.set_ylabel('All-mode OD index change (%)', labelpad=5)


def section(fig, letter, y, text):
    fig.text(3 / WIDTH, y / HEIGHT, letter, weight='bold', size=10, va='center')
    fig.text(8.5 / WIDTH, y / HEIGHT, text, weight='bold', size=8.0, va='center')


def draw(archive, output):
    obs, pairs = load_data(archive.resolve())
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 7, 'text.color': BLACK,
        'axes.labelcolor': BLACK, 'xtick.labelsize': 6.65, 'ytick.labelsize': 6.65,
        'pdf.fonttype': 42, 'legend.fontsize': 6.65,
    })
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor='white')
    section(fig, 'a', 115.5, 'Guangfozhao Expressway disruption')
    section(fig, 'b', 64.0, 'Rail service notices during Tropical Storm Co-may')

    for i, (key, color) in enumerate(ROAD):
        facet(fig, [16, 99][i], 78.5, 75, obs[obs.candidate_id.eq(key)], pairs.loc[key],
              color, i == 0, '2025-08-04', 9, [-3, 0, 3, 6, 9], (.5, 5.5), 6)
    for i, (key, color) in enumerate(RAIL):
        facet(fig, [16, 57.5, 99, 140.5][i], 27, 33.5, obs[obs.candidate_id.eq(key)], pairs.loc[key],
              color, i == 0, '2025-07-30', 4, [-3, -1, 0, 2, 4], (-.5, .5), 1)

    for y, label in [(68.4, 'Days since 4 August 2025'), (17.0, 'Days since 30 July 2025')]:
        fig.text(95 / WIDTH, y / HEIGHT, label, ha='center', va='center', size=7)

    direction_and_rain = [
        Line2D([], [], color=BLACK, label='First to second city', linewidth=1.1),
        Line2D([], [], color=BLACK, label='Reverse direction', linewidth=1.1, linestyle=REVERSE),
        Line2D([], [], color=BLACK, linestyle='none', marker='o', markersize=3.5,
               markeredgewidth=.7, markerfacecolor='white', label='Destination below both rainfall thresholds'),
    ]
    operations = [Patch(facecolor=GRAY_WINDOW, edgecolor='none', label='Full disruption days (a) or scheduled suspension day (b)'),
                  Line2D([], [], color='#444444', linewidth=.8, linestyle=REOPENING,
                         label='Partial reopening (a) or resumption announcement (b)')]
    for handles, y in [(direction_and_rain, 10.6), (operations, 4.35)]:
        fig.legend(handles=handles, loc='center', bbox_to_anchor=(.5, y / HEIGHT), ncol=len(handles),
                   frameon=False, handlelength=2.1, borderaxespad=0, columnspacing=1.5)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'china.pdf')
    fig.savefig(output / 'china.png', dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot the China transport interruptions.')
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(args.archive, args.output)
