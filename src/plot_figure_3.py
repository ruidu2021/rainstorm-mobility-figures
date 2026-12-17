import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


ALBERS = '+proj=aea +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +datum=WGS84 +units=m'
NATIONAL = (-2.72e6, 2.73e6, -1.98e6, 2.26e6)
REGIONAL = (.275e6, 1.44e6, -1.71e6, -.86e6)
LAND, BORDER = '#eeeeee', '#b0b0b0'
WET, WET_EDGE = '#c8e0ee', '#7ea6be'
LINK = '#b85513'
YEARS = ['2023–2024', '2025']
YEAR_COLORS = ['#195D94', '#B22233']
YEAR_MARKERS = ['o', 's']
GAP = LinearSegmentedColormap.from_list('coverage_gap', [
    '#195d94', '#5c92ba', '#c5c1be', '#df7a6a', '#b22233'])
WIDTH, HEIGHT = 180, 145


def table(tables, name):
    return pd.read_csv(tables / f'{name}.csv')


def load_tables(tables):
    xy = table(tables, 'map_city_coordinates')
    cities = table(tables, 'map_city_summary').merge(xy, on='city_id', how='left', validate='one_to_one')
    case, = table(tables, 'map_august_candidates').query('city_id == 440800').itertuples()
    origin, = xy.query('city_id == 440800').itertuples()
    wet = table(tables, 'figure_b_source').sort_values('od_weight', ascending=False)
    event, lead = table(tables, 'figure_c_source'), table(tables, 'figure_d_source')
    assert len(cities) == 334 and cities.n.sum() == 43335 and cities.x.notna().all()
    assert np.allclose(cities.diff_pp, 100 * (cities.mean_network - cities.mean_geo), atol=1e-6)
    assert case.date == '2025-08-05' and len(wet) == case.destination_count == 24
    assert wet.destination.is_unique and wet.plotted_od_link.tolist() == [True]*6 + [False]*18
    assert np.allclose([wet.od_weight.sum(), wet.geo_weight.sum()], [case.network, case.geo])
    assert len(event) == len(lead) == 6
    assert event.groupby('phase').n.first().tolist() == [27763, 15572]
    assert lead.groupby('phase').n.first().tolist() == [18214, 11399]
    for estimates in [event, lead]:
        assert estimates.low.le(estimates.estimate).all() and estimates.estimate.le(estimates.high).all()
    return cities, case, origin, wet, event, lead


def geometry(path, columns=None, **kwargs):
    data = gpd.read_file(path, columns=columns or [], **kwargs).to_crs(4326)
    data.geometry = data.geometry.make_valid().simplify(.015)
    return data


def position(x, y, width, height):
    return x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT


def heading(fig, x, y, letter, title):
    fig.text(x / WIDTH, y / HEIGHT, letter, weight='bold', size=10, va='center')
    fig.text((x + 5.5) / WIDTH, y / HEIGHT, title, weight='bold', size=7.6, va='center')


def map_frame(ax, extent, equal=True):
    ax.set(xlim=extent[:2], ylim=extent[2:], xticks=[], yticks=[],
           aspect='equal' if equal else 'auto')
    for spine in ax.spines.values():
        spine.set(color='#585858', linewidth=.53)


def scale_bar(ax, x, y, kilometres):
    length = kilometres * 1000
    ax.plot([x, x + length], [y, y], color='#202020', linewidth=.65, zorder=7)
    ax.plot([x, x + length], [y, y], '|', color='#202020', markersize=2.5, mew=.65, zorder=7)
    ax.annotate(f'{kilometres} km', (x + length / 2, y), xytext=(0, 3), textcoords='offset points',
                ha='center', va='bottom', fontsize=6, zorder=7)


def draw_national(fig, provinces, geographic, maritime, cities, origin):
    ax = fig.add_axes(position(3, 76, 88, 59))
    provinces.plot(ax=ax, facecolor=LAND, edgecolor=BORDER, linewidth=.32, zorder=1)
    ordered = cities.sort_values('diff_pp', key=lambda s: s.abs(), kind='stable')
    ax.scatter(ordered.x, ordered.y, c=ordered.diff_pp, cmap=GAP, norm=Normalize(-5, 5),
               s=8.5, alpha=.95, edgecolor='none', zorder=3)
    x0, x1, y0, y1 = REGIONAL
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, facecolor='none', edgecolor='#444444',
                           linewidth=.67, linestyle=(0, (3, 2)), zorder=4))
    ax.annotate('b', (x0, y1), xytext=(-5, 2), textcoords='offset points',
                ha='center', va='bottom', weight='bold', size=6.5, zorder=5)
    ax.scatter(origin.x, origin.y, s=26, facecolor='none', edgecolor='black', linewidth=.78, zorder=5)
    map_frame(ax, NATIONAL)
    scale_bar(ax, -2.44e6, -1.68e6, 500)

    inset = ax.inset_axes([.839, .042, .143, .235])
    geographic.plot(ax=inset, facecolor=LAND, edgecolor=BORDER, linewidth=.25)
    maritime.plot(ax=inset, color='#777777', linewidth=.42)
    map_frame(inset, (105, 124, 2.5, 23.7), equal=False)

    cax = fig.add_axes(position(21, 69.5, 52, 2.65))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-5, 5), cmap=GAP), cax=cax,
                       orientation='horizontal', extend='both', extendfrac=.035,
                       ticks=[-5, -2.5, 0, 2.5, 5])
    bar.ax.xaxis.set_major_formatter(FuncFormatter(tick_number))
    bar.ax.tick_params(direction='out', length=2, width=.65, pad=1.8, labelsize=6.5)
    bar.outline.set(edgecolor='#555555', linewidth=.42)
    fig.text(47 / WIDTH, 62.2 / HEIGHT, 'OD-weighted minus distance-matched coverage (pp)',
             ha='center', va='center', size=6.5)


def draw_regional(fig, provinces, prefectures, wet, origin, case):
    ax = fig.add_axes(position(94, 76, 83, 59))
    provinces.plot(ax=ax, facecolor=LAND, edgecolor='none', zorder=1)
    prefectures.plot(ax=ax, facecolor=WET, edgecolor=WET_EDGE, linewidth=.41, zorder=2)
    provinces.boundary.plot(ax=ax, color=BORDER, linewidth=.35, zorder=3)
    focus = wet[wet.plotted_od_link]
    for dest in reversed(list(focus.itertuples())):
        weight = dest.od_weight / focus.od_weight.max()
        link = FancyArrowPatch((origin.x, origin.y), (dest.x, dest.y),
                               arrowstyle='-', connectionstyle='arc3,rad=-.16',
                               shrinkA=1.7, shrinkB=1.3, color=LINK,
                               linewidth=.43 + 1.5 * weight, alpha=.56 + .38 * weight, zorder=4)
        ax.add_patch(link)
    ax.scatter(focus.x, focus.y, s=12, color=LINK, edgecolor='white', linewidth=.35, zorder=5)
    ax.scatter(origin.x, origin.y, s=28, facecolor='white', edgecolor='black', linewidth=.9, zorder=6)
    ax.annotate('Zhanjiang', (origin.x, origin.y), xytext=(3, -7), textcoords='offset points',
                ha='left', va='top', weight='bold', size=7, zorder=7)
    main_link = focus.iloc[0]
    ax.annotate('Guangzhou', (main_link.x, main_link.y), xytext=(0, 6), textcoords='offset points',
                ha='center', va='bottom', size=6.5, zorder=7)
    ax.text(.035, .965, '5 August 2025', transform=ax.transAxes, va='top', size=7, zorder=7)
    map_frame(ax, REGIONAL)
    scale_bar(ax, 1.265e6, -1.645e6, 100)
    assert wet.x.between(*REGIONAL[:2]).all() and wet.y.between(*REGIONAL[2:]).all()
    bx0, by0, bx1, by1 = prefectures.total_bounds
    assert REGIONAL[0] < bx0 < bx1 < REGIONAL[1] and REGIONAL[2] < by0 < by1 < REGIONAL[3]

    handles = [Patch(facecolor=WET, edgecolor=WET_EDGE, linewidth=.55, label='Cities in rainfall footprint'),
               Line2D([], [], color=LINK, linewidth=1.35, label='Six strongest OD links')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(135.5 / WIDTH, 71 / HEIGHT),
               frameon=False, ncol=2, handlelength=1.48, columnspacing=1.25, borderaxespad=0)
    fig.text(135.5 / WIDTH, 63.8 / HEIGHT,
             f'OD-weighted coverage {case.network:.1%}     Distance-matched coverage {case.geo:.1%}',
             ha='center', va='center', size=6.65)


def tick_number(x, _):
    return f'{x:g}'.replace('-', '−')


def statistical_axis(fig, x, width):
    ax = fig.add_axes(position(x, 17.0, width, 35.0))
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['bottom', 'left']:
        ax.spines[side].set(color='black', linewidth=.8)
    ax.tick_params(direction='out', length=2.5, width=.75, pad=3, colors='black')
    ax.axhline(0, color='#555555', linewidth=.58, linestyle=(0, (3, 2.2)), zorder=1)
    ax.set(ylim=(-1.55, 1.55), yticks=np.arange(-1.5, 1.51, .5),
           ylabel='Outflow change (pp)\nper 10 pp of coverage')
    ax.yaxis.set_major_formatter(FuncFormatter(tick_number))
    return ax


def estimates(ax, table, positions, phase, connect=False):
    color, marker = YEAR_COLORS[phase], YEAR_MARKERS[phase]
    if connect:
        ax.plot(positions, table.estimate, color=color, linewidth=.85,
                linestyle='-' if phase == 0 else (0, (3, 2)), zorder=2)
    ax.errorbar(positions, table.estimate, yerr=[table.estimate-table.low, table.high-table.estimate],
                fmt=marker, ms=4.25, mfc='white' if phase == 0 else color, mec=color, mew=.85,
                color=color, capsize=2.35, elinewidth=1, capthick=.75, zorder=3)


def draw(tables, basemap, prefecture_file, output):
    from matplotlib.transforms import Bbox

    cities, case, origin, wet, _, _ = load_tables(tables)
    geo = geometry(basemap / 'province_2025.shp')
    marine = geometry(basemap / 'ten_dash_line.shp')
    prefectures = geometry(prefecture_file, ['地级码'], encoding='gb18030')
    prefectures = prefectures[prefectures['地级码'].isin(wet.destination)].to_crs(ALBERS)
    assert prefectures['地级码'].is_unique and set(prefectures['地级码']) == set(wet.destination)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 7,
                         'xtick.labelsize': 6.75, 'ytick.labelsize': 6.75,
                         'legend.fontsize': 6.7, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor='white')
    heading(fig, 3, 140.4, 'a', 'Destination coverage across China')
    heading(fig, 94, 140.4, 'b', 'Rainfall footprint and OD links')
    provinces = geo.to_crs(ALBERS)
    draw_national(fig, provinces, geo, marine, cities, origin)
    draw_regional(fig, provinces, prefectures, wet, origin, case)
    bounds = Bbox.from_bounds(0, 59 / 25.4, WIDTH / 25.4, 86 / 25.4)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png'):
        fig.savefig(output / f'Fig_3.{extension}', bbox_inches=bounds, dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Draw the maps in Fig. 3.')
    parser.add_argument('tables', type=Path)
    parser.add_argument('basemap', type=Path)
    parser.add_argument('prefecture_file', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(args.tables, args.basemap, args.prefecture_file, args.output)
