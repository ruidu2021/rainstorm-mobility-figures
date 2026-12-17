import argparse
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from pyproj import Transformer

from case_style import BLUE, DOT, RED, SHADE, WIDTH, axes, canvas, fmt, heading, legend, save


HEIGHT = 132
DARK = '#424242'
MUTED = '#666666'
ROUTES = {'N': (BLUE, 'o', '-'), 'D': (RED, 's', (0, (4, 2)))}
PHASES = [
    ('Friday reduced service', '2023-09-29', '29 Sep', 'Reduced service', (12, 18)),
    ('Saturday after restoration', '2023-09-30', '30 Sep', 'After restoration', (6, 12)),
]


def plot_station_map(fig, stations, data):
    ax = axes(fig, 5, 72, 59, 50)
    project = Transformer.from_crs('EPSG:4326', 'EPSG:32618', always_xy=True)
    stations = stations.copy()
    stations['x'], stations['y'] = project.transform(stations.gtfs_longitude.to_numpy(),
                                                      stations.gtfs_latitude.to_numpy())
    included = stations[stations.included_1000]
    mid_x = (included.x.min() + included.x.max()) / 2
    mid_y = (included.y.min() + included.y.max()) / 2
    ax.set(xlim=(mid_x - 2900, mid_x + 2900), ylim=(mid_y - 2458, mid_y + 2458),
           aspect='equal', xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(visible=True, color='#777777', linewidth=.55)

    street_data = json.loads((data / 'figure_brooklyn_streets.geojson').read_text(encoding='utf-8'))
    streets = []
    for item in street_data['features']:
        geom = item['geometry']
        for line in geom['coordinates'] if geom['type'] == 'MultiLineString' else [geom['coordinates']]:
            longitude, latitude = np.asarray(line).T
            streets.append(np.column_stack(project.transform(longitude, latitude)))
    ax.add_collection(LineCollection(streets, colors='#e3e3e3', linewidths=.31, zorder=1))

    for route, (color, marker, _) in ROUTES.items():
        ordered = stations[stations.designated_route.eq(route)]
        points = ordered[ordered.included_1000]
        ax.plot(ordered.x, ordered.y, color=color, linewidth=1, alpha=.68, zorder=2)
        ax.scatter(points.x, points.y, marker=marker, s=26, color=color, edgecolors='white',
                   linewidths=.6, zorder=4)

    text_outline = [patheffects.withStroke(linewidth=2.15, foreground='white')]
    for station in included[included.designated_route.eq('D')].itertuples():
        ax.annotate(station.stop_name, (station.x, station.y), (-5, -1), textcoords='offset points',
                    ha='right', va='center', size=6.35, color=RED, path_effects=text_outline, zorder=5)
    shared = stations[stations.shared_complex][['x', 'y']].mean()
    ax.scatter(*shared, marker='x', s=24, linewidths=1, color=DARK, zorder=5)
    ax.annotate('62 St–New Utrecht Av\nExcluded shared complex', shared, (12, 3),
                textcoords='offset points', ha='left', va='bottom', size=6.05, color=DARK,
                arrowprops={'arrowstyle': '-', 'color': MUTED, 'lw': .5, 'shrinkA': 1, 'shrinkB': 4},
                path_effects=text_outline, zorder=5)
    west = mid_x - 2550
    south = mid_y - 2085
    ax.hlines(south, west, west + 500, color='black', linewidth=.9, zorder=3)
    ax.vlines([west, west + 500], south - 50, south + 50, color='black', linewidth=.75, zorder=3)
    ax.text(west + 250, south + 145, '500 m', ha='center', va='bottom', size=6.2,
            path_effects=text_outline, zorder=5)
    ax.annotate('', (.92, .92), (.92, .81), xycoords='axes fraction',
                arrowprops={'arrowstyle': '-|>', 'color': 'black', 'lw': .7}, zorder=5)
    ax.text(.92, .945, 'N', transform=ax.transAxes, ha='center', va='bottom', size=6.15,
            path_effects=text_outline, zorder=5)

    keys = [Line2D([], [], color=color, marker=marker, markersize=3.9, markeredgecolor='white',
                   markeredgewidth=.5, lw=.85, label=label)
            for (color, marker, _), label in zip(ROUTES.values(), ['Sea Beach (N)', 'West End (D)'], strict=True)]
    legend(fig, keys, 34.5, 66.2)


def plot_departures(fig, hourly, estimates):
    for index, (phase, day, label, subtitle, window) in enumerate(PHASES):
        ax = axes(fig, [83.5, 134][index], 81, 41, 35)
        ax.set_title(f'{label} · {subtitle}', loc='left', size=7.1, weight='bold', pad=5)
        ax.axvspan(*window, color=SHADE, linewidth=0, zorder=0)
        ax.axhline(100, color=MUTED, linewidth=.68, linestyle=DOT, zorder=1)
        ax.set(xlim=(6, 23), ylim=(0, 150), xticks=(6, 12, 18, 23), yticks=(0, 50, 100, 150))
        ax.set_xticklabels(['06:00', '12:00', '18:00', '23:00'])
        if index == 0:
            ax.set_ylabel('Departures (% of reference)', labelpad=3.5)
        else:
            ax.tick_params(labelleft=False)
        for route, (color, marker, style) in ROUTES.items():
            rows = hourly[hourly.date.eq(day) & hourly.route.eq(route)].sort_values('hour')
            phase_rows = rows[rows.hour.between(window[0], window[1] - 1)]
            assert rows.hour.tolist() == list(range(6, 23)) and (rows.baseline_departures > 0).all()
            summary = estimates.loc[phase, f'{route} departures']
            np.testing.assert_allclose(phase_rows[['departures', 'baseline_departures']].sum(),
                                       [summary.observed, summary.reference_mean], rtol=0, atol=1e-8)
            ax.plot(rows.hour + .5, 100 * rows.departures / rows.baseline_departures, color=color,
                    marker=marker, markersize=2.75, markeredgecolor='white', markeredgewidth=.45,
                    linestyle=style, linewidth=1.15, zorder=3)

    fig.text(129.3 / WIDTH, 70.6 / HEIGHT, 'Local time (EDT)', ha='center', va='center', size=7)
    keys = [Line2D([], [], color=color, marker=marker, markersize=3.4, linestyle=style,
                   linewidth=1.1, label=f'{route} line') for route, (color, marker, style) in ROUTES.items()]
    keys.append(Patch(facecolor=SHADE, edgecolor='#b5b5b5', linewidth=.55, label='Analysis window'))
    legend(fig, keys, 129.3, 63.5)


def plot_entry_changes(fig, estimates):
    ax = axes(fig, 33, 14.5, 62.5, 31.6)
    ax.set(xlim=(-102, 12), ylim=(-.55, 7.85), xticks=(-100, -75, -50, -25, 0),
           xlabel='Change in estimated entries (%)')
    ax.xaxis.set_major_formatter(FuncFormatter(fmt))
    ax.axvline(0, color='black', linewidth=.62, linestyle=DOT, zorder=1)
    groups = [('N', 'N stations', BLUE, 'o'), ('D', 'D stations', RED, 's'),
              ('combined', 'All ten stations', DARK, 'D')]
    y_groups = [[6.25, 5.30, 4.35], [2.35, 1.40, .45]]
    ax.set_yticks(np.ravel(y_groups), labels=[g[1] for g in groups] * 2)
    for (phase, _, label, _, (start, end)), positions in zip(PHASES, y_groups, strict=True):
        ax.text(-.45, positions[0] + .82, f'{label} · {start:02}:00–{end:02}:00',
                transform=ax.get_yaxis_transform(), va='center', weight='bold', size=6.7)
        for (key, _, color, marker), y in zip(groups, positions, strict=True):
            row = estimates.loc[phase, key]
            interval = ax.errorbar(row.change, y, xerr=[[row.change - row.lower], [row.upper - row.change]],
                                   fmt='none', ecolor='black', elinewidth=.8, capsize=2.65, capthick=.7,
                                   label='95% reference-day bootstrap interval', zorder=3)
            ax.plot(row.change, y, marker=marker, color=color, linestyle='none',
                    markeredgecolor='white', markeredgewidth=.42, markersize=4.25, zorder=4)
            if row.missing_station_hours:
                ax.plot([row.change, row.baseline_max_fill_change], [y, y], color=MUTED,
                        linestyle=DOT, linewidth=.68, zorder=2)
                ax.plot(row.baseline_max_fill_change, y, marker='o', mfc='white', mec=MUTED,
                        mew=.8, linestyle='none', markersize=4.15, zorder=5)
    return interval


def plot_d_share(fig, estimates):
    ax = axes(fig, 117, 14.5, 58, 31.6)
    ax.set(xlim=(0, 100), ylim=(-.46, 1.67), xticks=(0, 20, 40, 60, 80, 100),
           yticks=(1.05, .05), yticklabels=[p[2] for p in PHASES], xlabel='D share of estimated entries (%)')
    for (phase, *_), y in zip(PHASES, [1.05, .05], strict=True):
        row = estimates.loc[phase, 'D share']
        reference, observed = row.reference_mean, row.observed
        ax.hlines(y, min(reference, observed), max(reference, observed), color=RED, lw=.9, zorder=2)
        ax.plot(reference, y, marker='o', mfc='white', mec=RED, mew=.85,
                linestyle='none', markersize=4.6, zorder=4)
        ax.plot(observed, y, marker='s', color=RED, markeredgecolor='white', markeredgewidth=.45,
                linestyle='none', markersize=5.25, zorder=4)
        ax.annotate(f'{reference:.1f}%', (reference, y), (0, -7), textcoords='offset points',
                    ha='center', va='top', color=DARK, size=6.55)
        ax.annotate(f'{observed:.1f}%', (observed, y), (0, 6), textcoords='offset points',
                    ha='center', va='bottom', color=RED, size=7, weight='bold')
        if row.missing_station_hours:
            sensitivity = row.baseline_max_fill_observed
            ax.plot(sensitivity, y, marker='o', mfc='white', mec=MUTED, mew=.8,
                    linestyle='none', markersize=4.15, zorder=5)
            ax.annotate(f'{sensitivity:.1f}%', (sensitivity, y), (0, 6), textcoords='offset points',
                        ha='center', va='bottom', color=MUTED, size=6.55)

    keys = [
        Line2D([], [], marker='o', mfc='white', mec=RED, mew=.85, markersize=4.3, ls='none', label='Reference'),
        Line2D([], [], marker='s', mfc=RED, mec='white', mew=.45, markersize=4.9, ls='none', label='Event'),
    ]
    legend(fig, keys, 146, 46.2)


def draw(data, output):
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 7,
                         'xtick.labelsize': 6.65, 'ytick.labelsize': 6.65, 'legend.fontsize': 6.5,
                         'pdf.fonttype': 42})
    stations = pd.read_csv(data / 'station_groups.csv')
    hourly = pd.read_csv(data / 'figure_hourly.csv')
    estimates = pd.read_csv(data / 'phase_estimates.csv').query('radius_m == 1000').set_index(['phase', 'measure'])
    assert stations[stations.included_1000].designated_route.value_counts().to_dict() == {'N': 7, 'D': 3}
    assert not stations.loc[stations.shared_complex, 'included_1000'].any()
    assert all(estimates.loc[p[0], 'n_reference'].eq(5).all() for p in PHASES)
    fig = canvas(HEIGHT)
    heading(fig, 'a', 'Brooklyn station groups', 4, 127)
    heading(fig, 'b', 'Hourly train departures', 72, 127)
    heading(fig, 'c', 'Change in estimated station entries', 4, 53.9)
    heading(fig, 'd', 'D station-group share', 104, 53.9)
    plot_station_map(fig, stations, data)
    plot_departures(fig, hourly, estimates)
    interval = plot_entry_changes(fig, estimates)
    plot_d_share(fig, estimates)
    legend(fig, [interval,
        Line2D([], [], marker='o', mfc='white', mec=MUTED, mew=.8, markersize=4.15, ls='none',
               label='Missing station-hours filled with same-hour reference maxima'),
    ], 90, 3.1)
    save(fig, output, 'new_york')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot the New York subway case.')
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(args.data, args.output)
