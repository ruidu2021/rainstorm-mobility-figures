"""Compose the revised main-text figures from the archived statistical inputs."""
from pathlib import Path
import argparse

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from pyproj import Geod, Transformer

import destination_maps as geography
import plot_figure_3 as models
import statistical_panels as stats
from bootstrap_display import draw_bootstrap_bars


WIDTH = 180
PROJECT = Transformer.from_crs(4326, geography.ALBERS, always_xy=True)
UNPROJECT = Transformer.from_crs(geography.ALBERS, 4326, always_xy=True)
GEOD = Geod(ellps='WGS84')


def box(fig, x, y, width, height):
    return (x / WIDTH, y / fig.mm_height, width / WIDTH, height / fig.mm_height)


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), facecolor='white')
    fig.mm_height = height
    return fig


def heading(fig, x, y, letter, title):
    fig.text(x / WIDTH, y / fig.mm_height, letter, weight='bold', size=10, va='center')
    fig.text((x + 5.5) / WIDTH, y / fig.mm_height, title,
             weight='bold', size=7.6, va='center')


def black_axes(ax):
    for spine in ax.spines.values():
        spine.set(visible=True, color='black', linewidth=.8)
    ax.tick_params(direction='out', length=2.5, width=.75, pad=2.8, colors='black')
    return ax


def scale_bar(ax):
    x, y = -2.43e6, -1.68e6
    lon, lat = UNPROJECT.transform(x, y)
    lo, hi = 0, 600_000
    for _ in range(24):
        mid = (lo + hi) / 2
        lon2, lat2 = UNPROJECT.transform(x + mid, y)
        if GEOD.inv(lon, lat, lon2, lat2)[2] < 500_000:
            lo = mid
        else:
            hi = mid
    end = x + (lo + hi) / 2
    ax.plot([x, end], [y, y], color='black', lw=.85, zorder=5)
    ax.vlines([x, end], y - 34_000, y + 34_000, color='black', lw=.75, zorder=5)
    ax.annotate('500 km', ((x + end) / 2, y), xytext=(0, 3),
                textcoords='offset points', ha='center', va='bottom', size=6.2)


def graticule(ax):
    left, right = ax.get_xlim()
    _, top = ax.get_ylim()
    lats, lons = np.linspace(5, 63, 260), np.linspace(59, 144, 300)
    x_ticks, lon_labels, y_ticks, lat_labels = [], [], [], []
    style = dict(color='#a9a9a9', lw=.34, linestyle=(0, (3, 2)), zorder=1.5)
    for lon in range(70, 141, 10):
        x, y = PROJECT.transform(np.full_like(lats, lon), lats)
        ax.plot(x, y, **style)
        crossing = np.interp(top, y, x)
        if left + 120_000 < crossing < right - 120_000:
            x_ticks.append(crossing)
            lon_labels.append(f'{lon}°E')
    for lat in range(20, 51, 10):
        x, y = PROJECT.transform(lons, np.full_like(lons, lat))
        ax.plot(x, y, **style)
        y_ticks.append(np.interp(left, x, y))
        lat_labels.append(f'{lat}°N')
    ax.set_xticks(x_ticks, lon_labels)
    ax.set_yticks(y_ticks, lat_labels)
    ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, labelsize=6)
    ax.tick_params(axis='y', labelsize=6)


def maps(fig, tables, basemap):
    folder = tables
    cities = pd.read_csv(folder / 'figure_1_city_source.csv')
    totals = pd.read_csv(folder / 'figure_1_period_totals.csv', index_col='period')
    assert cities.groupby('period').origin_days.agg(['size', 'sum']).to_numpy().tolist() == [
        [317, 4431], [307, 2288]]
    provinces = geography.read_geometry(basemap / 'province_2025.shp')
    maritime = geography.read_geometry(basemap / 'ten_dash_line.shp')
    national = provinces.to_crs(geography.ALBERS)
    points = gpd.GeoDataFrame(cities, geometry=gpd.points_from_xy(cities.longitude, cities.latitude),
                              crs=4326).to_crs(geography.ALBERS)
    for letter, left, (period, year) in zip('ab', (13, 103), geography.PERIODS.items(), strict=True):
        row = totals.loc[period]
        heading(fig, left - 9, 146, letter, year)
        fig.text(left / WIDTH, 140 / fig.mm_height,
                 f'{row.cities:.0f} cities, {row.origin_days:,.0f} origin-days', size=6.6)
        geography.draw_map(fig, box(fig, left, 73, 74, 58),
                           points.loc[points.period.eq(period)], national, provinces, maritime)
        ax = fig.axes[-1]
        black_axes(ax)
        ax.collections[0].set(facecolor='#f4f4f4', edgecolor='#737373', linewidth=.33)
        ax.collections[1].set(edgecolor='#444444', linewidth=.18, alpha=.79)
        national.dissolve().boundary.plot(ax=ax, color='#242424', linewidth=.52, zorder=1.6)
        graticule(ax)
        scale_bar(ax)
        inset, = ax.child_axes
        for spine in inset.spines.values():
            spine.set(color='black', linewidth=.55)

    cax = fig.add_axes(box(fig, 13, 62, 95, 3))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 100), cmap=geography.COLOR),
                       cax=cax, orientation='horizontal', ticks=[0, 25, 50, 75, 100])
    bar.outline.set(linewidth=.55, edgecolor='black')
    cax.tick_params(colors='black', length=2.3, width=.65, labelsize=6)
    cax.set_xlabel('Median share of baseline outflow to lower-rainfall destinations (%)', labelpad=2)
    size_ax = fig.add_axes(box(fig, 118, 60, 59, 10))
    size_ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    size_ax.axis('off')
    size_ax.text(.5, .99, 'Sampled storm days per origin', ha='center', va='top', size=7)
    for x, days in zip([.12, .37, .62, .87], [1, 5, 15, 30], strict=True):
        size_ax.scatter(x, .43, s=geography.CIRCLE_AREA * days, c='#666666',
                        edgecolors='#444444', linewidths=.18, alpha=.79)
        size_ax.text(x, .03, str(days), ha='center', va='bottom', size=6)


def legend(fig, y):
    handles = [
        Line2D([], [], label=label, color=color, marker=marker, linewidth=1, markersize=4,
               markerfacecolor='white' if i == 0 else color, markeredgewidth=.8)
        for i, (label, color, marker) in enumerate(zip(
            stats.YEAR_LABELS, stats.YEAR_COLORS, stats.YEAR_MARKERS, strict=True))
    ]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.5, y / fig.mm_height),
               frameon=False, ncol=2, handlelength=1.4, columnspacing=1.7)


def save(fig, name, output):
    for ext in ['pdf', 'png']:
        fig.savefig(output / f'{name}.{ext}', dpi=600)
    plt.close(fig)


def figure_one(joint, offset, decomposition, tables, basemap, output):
    fig = canvas(152)
    maps(fig, tables, basemap)
    for letter, x, title in [
        ('c', 3, 'Share gains with flow loss'),
        ('d', 59, 'Offset from destination mix'),
        ('e', 115, 'Destination rainfall exposure'),
    ]:
        heading(fig, x, 48, letter, title)
    a = black_axes(fig.add_axes(box(fig, 15, 13, 35, 30)))
    b = black_axes(fig.add_axes(box(fig, 73, 13, 34, 30)))
    draw_bootstrap_bars(a, b, joint, offset, tables)
    for ax in (a, b):
        black_axes(ax)
    a.set_ylim(0, 47)
    b.set_ylabel('Flow offset\n(pp of baseline outflow)')
    b.yaxis.set_major_formatter(FuncFormatter(stats.number_tick))
    ax = black_axes(fig.add_axes(box(fig, 139, 13, 38, 30)))
    pairs = [stats.by_period(decomposition, f'outcome == "{key}"')
             for key in ('total', 'volume', 'mix')]
    stats.forest(ax, pairs, ['Total', 'Total outflow', 'Destination mix'],
                 100, (-5.65, .42), [-5, -4, -3, -2, -1, 0], 'Change in exposure proxy (×100)')
    ax.set_ylim(2.73, -.58)
    for row, pair in enumerate(pairs):
        estimate = pair.iloc[1].estimate * 100
        ax.annotate(f'{estimate:.2f}'.replace('-', '−'), (estimate, row + .17),
                    xytext=(0, -5.5), textcoords='offset points', ha='center',
                    va='top', size=6, color=stats.YEAR_COLORS[1])
    legend(fig, 2.5)
    save(fig, 'Fig_1', output)


def figure_two(coverage, event, lead, output):
    fig = canvas(121)
    labels = ['Main, OD-weighted', 'Main, equal weights',
              'Strict, OD-weighted', 'Strict, equal weights']
    designs = [
        ('a', 3, 31, 'Destination coverage and total outflow', 'flow_reduction',
         100, (-1.17, 3.12), [-1, 0, 1, 2, 3], 'Outflow reduction (pp per 10 pp of coverage)'),
        ('b', 94, 122, 'Destination coverage and destination mix', 'mix_gain',
         1000, (-4.35, 2.14), [-4, -3, -2, -1, 0, 1, 2],
         'Reduction from destination mix\n(×1,000 per 10 pp of coverage)'),
    ]
    for letter, x, left, title, outcome, factor, limits, ticks, xlabel in designs:
        heading(fig, x, 115, letter, title)
        pairs = [stats.by_period(coverage, f'outcome == "{outcome}" and definition == "{definition}" '
                                          f'and measure == "{measure}"')
                 for definition in stats.DEFINITIONS for measure in stats.MEASURES]
        ax = black_axes(fig.add_axes(box(fig, left, 73, 55, 36)))
        stats.forest(ax, pairs, labels, factor, limits, ticks, xlabel)

    keys = [('OD only', 'network'), ('Main', 'network'), ('Main', 'geo')]
    days = np.array([-14, -7, 0])
    heading(fig, 3, 57, 'c', 'Event-day outflow and distance adjustment')
    heading(fig, 94, 57, 'd', 'Event day and matched prior weekdays')
    c = black_axes(fig.add_axes(box(fig, 18, 16, 68, 35)))
    d = black_axes(fig.add_axes(box(fig, 109, 16, 68, 35)))
    for ax in (c, d):
        stats.zero_line(ax, vertical=False)
        ax.set(ylim=(-1.55, 1.55), yticks=np.arange(-1.5, 1.51, .5),
               ylabel='Outflow change (pp)\nper 10 pp of coverage')
        ax.yaxis.set_major_formatter(FuncFormatter(stats.number_tick))
    for phase, shift in enumerate([-.14, .14]):
        coefficients = event[event.phase.eq(phase)].set_index(['specification', 'term']).loc[keys]
        models.estimates(c, coefficients, np.arange(3) + shift, phase)
        leads = lead[lead.phase.eq(phase)].set_index('outcome').loc[['lead14', 'lead7', 'flow_change']]
        models.estimates(d, leads, days + shift * 2, phase)
    c.set(xlim=(-.48, 2.48), xticks=np.arange(3),
          xticklabels=['OD coverage\nalone', 'OD coverage\nadjusted',
                       'Distance-matched\ncoverage, adjusted'])
    d.set(xlim=(-16, 2), xticks=days, xlabel='Days relative to event day')
    d.xaxis.set_major_formatter(FuncFormatter(stats.number_tick))
    legend(fig, 3.5)
    save(fig, 'Fig_2', output)


def main():
    parser = argparse.ArgumentParser(description='Draw Figs. 1 and 2 from archived tables.')
    parser.add_argument('tables', type=Path)
    parser.add_argument('basemap', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'text.color': 'black',
                         'axes.labelcolor': 'black', 'axes.labelsize': 7,
                         'xtick.labelsize': 6.75, 'ytick.labelsize': 6.75, 'pdf.fonttype': 42})
    joint, offset, decomposition, coverage = stats.load_tables(args.tables)
    event = models.table(args.tables, 'figure_c_source')
    lead = models.table(args.tables, 'figure_d_source')
    figure_one(joint, offset, decomposition, args.tables, args.basemap, args.output)
    figure_two(coverage, event, lead, args.output)


if __name__ == '__main__':
    main()
