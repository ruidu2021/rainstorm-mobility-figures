import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter


ALBERS = '+proj=aea +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +datum=WGS84 +units=m'
PERIODS = {'2023-24 development': '2023–2024', '2025 holdout': '2025'}
INK, MUTED = '#18232e', '#43515e'
LAND, BORDER = '#ebebeb', '#aeb0b2'
CIRCLE_AREA = 3.0  # points squared per origin-day, shared by both periods
CIRCLE_ALPHA = .63
COLOR = LinearSegmentedColormap.from_list('destination_share', [
    '#a21d48', '#e06357', '#c6bac0', '#488bc0', '#1d477b'])


def read_geometry(path):
    frame = gpd.read_file(path, columns=[]).to_crs(4326)
    frame.geometry = frame.geometry.make_valid().simplify(.018)
    return frame


def draw_map(fig, position, points, provinces, inset_provinces, maritime):
    ax = fig.add_axes(position)
    ax.set_facecolor('white')
    provinces.plot(ax=ax, facecolor=LAND, edgecolor=BORDER, linewidth=.27, zorder=1)
    # Draw smaller circles over larger ones to retain the centres of neighbouring cities.
    points = points.sort_values(['origin_days', 'city_id'], ascending=[False, True])
    ax.scatter(points.geometry.x, points.geometry.y,
               s=CIRCLE_AREA * points.origin_days,
               c=points.median_baseline_share, cmap=COLOR, norm=Normalize(0, 1),
               edgecolors='none', linewidths=0, alpha=CIRCLE_ALPHA, zorder=2)
    ax.set(xlim=(-2.72e6, 2.73e6), ylim=(-1.98e6, 2.26e6), xticks=[], yticks=[], aspect='equal')
    for side in ax.spines.values():
        side.set(color='#dedede', linewidth=.42)
    assert points.geometry.x.between(*ax.get_xlim()).all()
    assert points.geometry.y.between(*ax.get_ylim()).all()

    inset = ax.inset_axes([.837, .033, .145, .243])
    inset.set_facecolor('white')
    inset_provinces.plot(ax=inset, facecolor=LAND, edgecolor=BORDER, linewidth=.25)
    maritime.plot(ax=inset, color='#858a90', linewidth=.45)
    inset.set(xlim=(105, 124), ylim=(2.5, 23.7), xticks=[], yticks=[], aspect='auto')
    for side in inset.spines.values():
        side.set(color='#c7c9cb', linewidth=.4)
