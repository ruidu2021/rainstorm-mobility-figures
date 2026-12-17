"""Plot the Seoul and London case graphics from archived inputs."""
import argparse
from datetime import date
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from case_inputs import EVENT, STATIONS, load_daily, load_hourly, load_london, sum_entries
from case_inputs import FOCUS as STATION_FOCUS
from case_style import BLUE, DOT, FOCAL, ORANGE, RED, SHADE, WIDTH, axes, canvas, fmt
from case_style import heading, legend, save, signed, time_axis, zero


COMPOSITION_BLUE, COMPOSITION_RED = '#488bc0', '#e06357'
# Equally spaced samples from the supplied reference image's horizontal colour bar.
REFERENCE_HEATMAP = [
    '#2f3791', '#3053a0', '#386db1', '#528cbe', '#6ca6d2', '#8abbdb', '#a3d2e7',
    '#c2e0ee', '#e0f0f9', '#f4f6d9', '#fffbbe', '#ffeea8', '#ffe190', '#ffcd7a',
    '#ffb763', '#ff954f', '#ff7343', '#e75333', '#d52c27', '#bb0021', '#a00020',
]
LONDON_SCOPES = ['closed_station', 'north_alternative', 'south_alternative',
                 'alternatives_total', 'three_station_corridor']
SEOUL_GROUPS = [
    ('2022-08-09', '9 Aug 2022', BLUE, 'o', -0.35,
     ['Affected Line 9 interior 7', 'Dongjak Line 4', 'Observed rail corridor total']),
    ('2024-07-18', '18 Jul 2024', ORANGE, 's', 0.35,
     ['Affected Line 1 interior 16', 'Alternative Dobongsan Line 7', 'Observed rail corridor total']),
]


def seoul_residuals(source, peak):
    weather = json.loads((source / 'weather.json').read_text())['daily']
    days = [d for d, rain in zip(weather['time'], weather['precipitation_sum'], strict=True)
            if d != EVENT and date.fromisoformat(d).weekday() == 1 and rain <= 10]
    raw = load_hourly(source / "seoul_hourly_lines_1_8_2022.csv")
    residuals = {}
    for name, *_ in FOCAL:
        # The hourly archive starts at 06:00, so positions 1 to 3 cover 07:00–10:00.
        y = np.array([sum(sum(raw[d, *key][1:4]) for key in STATION_FOCUS[name]) for d in days])
        event = sum(sum(raw[EVENT, *key][1:4]) for key in STATION_FOCUS[name])
        residuals[name] = y - (y.sum() - y) / (len(y) - 1)
        row = peak.loc[name, 'peak_07_10']
        assert len(y) == row.n_baseline == 16
        np.testing.assert_allclose([y.mean(), event-y.mean(), residuals[name].min(), residuals[name].max()],
                                   [row.expected, row.delta, row.placebo_min, row.placebo_max], atol=.0051, rtol=0)
    return residuals


def seoul_2022(source, output):
    hourly = pd.read_csv(source / 'hourly_model_results.csv').query('specification == "main"').set_index(['group', 'window'])
    residuals = seoul_residuals(source, hourly)
    fig = canvas(121)
    heading(fig, 'a', 'Hourly entries at operating services', 3, 116.5)
    heading(fig, 'b', 'Morning change and reference-day variation', 3, 49.5)

    top = axes(fig, 23, 64, 152, 39)
    top.axvspan(6, 14, color=SHADE, linewidth=0, zorder=0)
    zero(top)
    for hour, label in [(14, 'Line 9 resumes'), (18, 'Dongjak L9 reopens')]:
        top.axvline(hour, color='#444444', lw=.8, linestyle=DOT, zorder=2)
        top.text(hour + .13, .94, label, transform=top.get_xaxis_transform(), va='top', size=6.6)
    starts = np.arange(6, 21)
    handles = []
    for name, col, symbol, style in FOCAL:
        points = hourly.loc[[(name, f'hour_{h:02}') for h in starts], 'delta'].to_numpy()
        top.stairs(points, np.arange(6, 22), baseline=None,
                   linewidth=1.12, color=col, linestyle=style, zorder=3)
        top.plot(starts + .5, points, marker=symbol, color=col, linestyle='none', markersize=3.1, zorder=4)
        handles.append(Line2D([], [], color=col, marker=symbol, ls=style, linewidth=1.1,
                              markersize=3.1, label=name))
    legend(fig, handles, 100, 109)
    time_axis(top, 21, '9 August 2022')
    top.set(ylim=(-1220, 690), yticks=[-1000, -500, 0, 500])

    bottom = axes(fig, 43, 12, 132, 30)
    zero(bottom, vertical=True)
    for j, (name, color, symbol, _) in enumerate(FOCAL):
        points = residuals[name]
        event = hourly.loc[(name, 'peak_07_10'), 'delta']
        bottom.hlines(j, points.min(), points.max(), color='#a4a4a4', linewidth=.8, zorder=2)
        shifts = np.tile([-.10, .10, -.17, .17], 4)
        bottom.scatter(np.sort(points), j + shifts, s=9.5, color='#8b8b8b', alpha=.66, edgecolors='none', zorder=3)
        bottom.scatter(event, j, s=22, color=color, marker=symbol, zorder=4)
        bottom.annotate(signed(event), (event, j), xytext=(5 if event > 0 else -5, 0),
                        textcoords='offset points', ha='left' if event > 0 else 'right', va='center',
                        color=color, size=7, weight='bold')
    bottom.set(xlim=(-750, 1490), xticks=[-500, 0, 500, 1000, 1400], ylim=(2.5, -.5), yticks=range(3),
               yticklabels=[name for name, *_ in FOCAL], xlabel='Entries minus baseline, 07:00–10:00 (trips)')
    bottom.xaxis.set_major_formatter(FuncFormatter(fmt))
    legend(fig, [Line2D([], [], color='#8b8b8b', marker='o', ls='none', markersize=3.2,
                        label='Reference-day residuals (n = 16)'),
                 Line2D([], [], color=BLUE, marker='o', ls='none', markersize=3.8, label='Flood-day estimate')],
           139, 48.5)
    save(fig, output, 'seoul_hourly')


def reference_days(row):
    days = pd.to_datetime(row.baseline_dates.split())
    assert len(days) == row.n_days and days.is_unique
    return days


def daily_comparisons(seoul_daily, daily_snapshot):
    estimates = pd.read_csv(seoul_daily / 'daily_replication.csv').query('model == "main"').set_index(['event', 'series'])
    scope = pd.read_csv(seoul_daily / 'station_scope.csv').groupby(['event', 'series'])
    raw = load_daily(daily_snapshot)
    series = {}
    for event, _, _, _, _, groups in SEOUL_GROUPS:
        for group in groups:
            row = estimates.loc[(event, group)]
            stations = scope.get_group((event, group))
            values = sum_entries(raw, set(zip(stations.line, stations.station, strict=True)))
            baseline = values.loc[reference_days(row)].to_numpy()
            actual = values.loc[pd.Timestamp(event)]
            assert actual == row.actual and round(baseline.mean(), 2) == row.baseline
            loo = (baseline.sum() - baseline) / (len(baseline) - 1)
            residual = baseline - loo
            np.testing.assert_allclose([residual.min(), residual.max()],
                                       [row.placebo_min, row.placebo_max], atol=.0051, rtol=0)
            pct = 100 * (actual / baseline.mean() - 1)
            assert round(pct, 2) == row.pct
            series[event, group] = (100 * residual / loo, pct)
    return series


def hourly_bootstrap(seoul_daily):
    table = pd.read_csv(seoul_daily / 'hourly_replication.csv').query(
        'model == "main" and station == "도봉산"').set_index('window')
    hours = np.arange(6, 22)
    archived = table.loc[[f'hour_{h:02}' for h in hours]]
    columns = [f'{h:02}시-{h+1:02}시' for h in hours]
    raw = pd.read_csv(seoul_daily / 'hourly_2024.csv', encoding='cp949',
                      usecols=['날짜', '호선', '역명', '구분', *columns])
    target = raw[raw['호선'].astype(str).str.strip().str.replace('호선', '', regex=False).eq('7') &
                 raw['역명'].str.strip().eq('도봉산') & raw['구분'].str.strip().eq('승차')].copy()
    target['날짜'] = pd.to_datetime(target['날짜'])
    target = target.set_index('날짜')
    assert target.index.is_unique and archived.baseline_dates.nunique() == 1
    days = reference_days(archived.iloc[0])
    assert len(days) == 15
    actual = target.loc[pd.Timestamp('2024-07-18'), columns].to_numpy(dtype=float)
    baseline = target.loc[days, columns].to_numpy(dtype=float)
    estimates = actual - baseline.mean(axis=0)
    np.testing.assert_array_equal(actual, archived.actual)
    np.testing.assert_allclose(estimates, archived.delta, atol=.0051, rtol=0)
    rng = np.random.default_rng(20261127)
    draw_ids = rng.integers(len(days), size=(3000, len(days)))
    # Each resampled day supplies the entire hourly profile.
    draws = actual - baseline[draw_ids].mean(axis=1)
    return table, hours, estimates, draws


def raincloud(ax, samples, y, color):
    grid = np.linspace(samples.min(), samples.max(), 120)
    density = gaussian_kde(samples)(grid)
    ax.fill_between(grid, y - .08, y - .08 - .2 * density / density.max(),
                    facecolor=color, edgecolor=color, linewidth=.52, alpha=.28, zorder=2)
    ax.boxplot(samples, orientation='horizontal', positions=[y], widths=.14,
               manage_ticks=False, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='white', edgecolor=color, linewidth=.68),
               medianprops=dict(color=color, linewidth=1),
               whiskerprops=dict(color=color, linewidth=.64), capprops=dict(color=color, linewidth=.64))
    shifts = np.resize([.14, .21, .28, .18, .25], len(samples))
    ax.scatter(np.sort(samples), y + shifts, s=7.5, color=color, alpha=.65, edgecolors='none', zorder=4)


def plot_seoul(seoul_daily, daily_snapshot, output):
    daily = daily_comparisons(seoul_daily, daily_snapshot)
    hourly, hours, estimates, draws = hourly_bootstrap(seoul_daily)
    fig = canvas(154)
    heading(fig, 'a', 'Daily entry changes and reference-day distributions', 3, 149)
    heading(fig, 'b', 'Hourly changes at Dobongsan Line 7', 3, 68)
    top = axes(fig, 42, 84, 132, 49)
    zero(top, vertical=True)
    centres = np.arange(3) * 1.65
    for event, _, color, symbol, shift, groups in SEOUL_GROUPS:
        for y, group in zip(centres + shift, groups, strict=True):
            baseline, flood = daily[event, group]
            raincloud(top, baseline, y, color)
            top.scatter(flood, y, s=25, marker=symbol, color=color,
                        edgecolor='white', linewidth=.42, zorder=5)
            top.annotate(signed(flood, 1) + '%', (flood, y), xytext=(4 if flood > 0 else -4, 0),
                         textcoords='offset points', ha='left' if flood > 0 else 'right', va='center',
                         color=color, size=6.8)
    top.set(xlim=(-87, 53), xticks=[-80, -60, -40, -20, 0, 20, 40],
            ylim=(4.08, -.82), yticks=centres,
            yticklabels=['Affected stations', 'Focal alternative', 'Observed rail corridor'],
            xlabel='Change from same-weekday reference (%)')
    top.xaxis.set_major_formatter(FuncFormatter(fmt))
    event_handles = [Line2D([], [], color=color, marker=symbol, ls='none', markersize=4.2,
                            label=f'{label} ({16 if shift < 0 else 15} reference days)')
                     for _, label, color, symbol, shift, _ in SEOUL_GROUPS]
    legend(fig, event_handles, 102, 140)

    bottom = axes(fig, 22, 13, 152, 42)
    shade_start, shade_end = 12 + 50/60, 17 + 40/60
    bottom.axvspan(shade_start, shade_end, color=SHADE, linewidth=0, zorder=0)
    zero(bottom)
    for hour in [shade_start, shade_end]:
        bottom.axvline(hour, color='#444444', lw=.75, linestyle=DOT, zorder=2)
    bottom.bar(hours + .5, estimates, width=.61, color='#e6a16d', edgecolor=ORANGE, linewidth=.55, zorder=3)
    rng = np.random.default_rng(20261128)
    shown = draws[rng.choice(len(draws), 48, replace=False)]
    for j, hour in enumerate(hours):
        x = hour + .36 + rng.uniform(-.047, .047, size=len(shown))
        bottom.scatter(x, shown[:, j], s=5, color=ORANGE, alpha=.27, edgecolors='none', zorder=4)
    low, high = np.quantile(draws, [.025, .975], axis=0)
    bottom.errorbar(hours + .53, estimates, yerr=[estimates-low, high-estimates], fmt='none',
                    ecolor='black', linewidth=.77, capsize=1.9, capthick=.72, zorder=5)
    label_y = 476
    for start, end, key in [(13, 17, 'interrupted_13_17'), (18, 21, 'restored_18_21')]:
        change = hourly.loc[key, 'delta']
        assert abs(estimates[start-6:end-6].sum() - change) < .0051
        bottom.hlines(label_y - 22, start, end, color=ORANGE, linewidth=.66)
        bottom.text((start+end)/2, label_y, f'{start:02}:00–{end:02}:00  {signed(change)}',
                    ha='center', va='bottom', color=ORANGE, size=6.5)
    time_axis(bottom, 22, '18 July 2024')
    assert shown.min() > -180 and max(shown.max(), high.max()) < label_y - 22
    bottom.set(ylim=(-180, 540), yticks=[-100, 0, 100, 200, 300, 400, 500])
    legend(fig, [Patch(facecolor=SHADE, edgecolor='none', label='Line 1 suspension'),
                 Line2D([], [], color=ORANGE, marker='o', ls='none', markersize=3.2, label='Bootstrap draws'),
                 Line2D([], [], color='black', linewidth=.77, label='Pointwise 95% interval')], 105, 61.3)
    save(fig, output, 'seoul_daily')


def london_comparisons(london):
    results = pd.read_csv(london / 'london_replication_results.csv').query(
        'period == "primary_flood" and direction == "entry"').set_index(['scope', 'specification'])
    main = results.loc[('three_station_corridor', 'main')]
    days = main.control_dates.split()
    assert len(days) == main.n == 13
    entries, _, _ = load_london(london)
    network = entries.loc[days + [main.date], STATIONS['three_station_corridor']]
    nearby = network[STATIONS['alternatives_total']].sum(axis=1)
    closed = network['Turnpike Lane']
    adjacent_counts = [nearby.loc[days].mean(), nearby.loc[main.date]]
    closed_counts = [closed.loc[days].mean(), closed.loc[main.date]]
    expected_share = 100 * adjacent_counts[0] / (adjacent_counts[0] + closed_counts[0])
    observed_share = 100 * adjacent_counts[1] / (adjacent_counts[1] + closed_counts[1])
    assert np.round(adjacent_counts).tolist() == [11952, 10775]
    assert np.round([expected_share, observed_share], 1).tolist() == [66.4, 72.9]
    residuals = []
    for scope in LONDON_SCOPES:
        observed = network.loc[days, STATIONS[scope]].sum(axis=1).to_numpy()
        remainder = (observed.sum() - observed) / (len(observed) - 1)
        residual = observed - remainder
        estimate = results.loc[(scope, 'main')]
        assert estimate.control_dates.split() == days
        np.testing.assert_allclose([residual.min(), residual.max()],
                                   [estimate.placebo_min, estimate.placebo_max], atol=.00051, rtol=0)
        residuals.append(residual)
    return (results, nearby.loc[days], 100 * nearby.loc[days] / network.loc[days].sum(axis=1),
            adjacent_counts, closed_counts, residuals)


def sunday_strip(ax, samples, expected, observed, xlabel, limits, ticks):
    ax.axvline(expected, color=BLUE, lw=.67, linestyle=DOT, zorder=1)
    ax.boxplot(samples, orientation='horizontal', positions=[0], widths=.24, manage_ticks=False,
               patch_artist=True, showfliers=False,
               boxprops={'facecolor': '#e9e9e9', 'edgecolor': '#858585', 'linewidth': .68},
               medianprops={'color': '#555555', 'linewidth': .85},
               whiskerprops={'color': '#858585', 'linewidth': .68},
               capprops={'color': '#858585', 'linewidth': .68})
    shifts = np.resize([.23, .33, .43, .28, .38], len(samples))
    ax.scatter(np.sort(samples), shifts, s=10, color='#898989', edgecolors='none', zorder=3)
    ax.scatter(expected, -.29, s=25, color=BLUE, marker='D', edgecolor='white', linewidth=.4, zorder=4)
    ax.scatter(observed, -.29, s=25, color=RED, edgecolor='white', linewidth=.4, zorder=4)
    ax.set(ylim=(-.48, .55), yticks=[], xlim=limits, xticks=ticks, xlabel=xlabel)


def plot_london(london, output):
    results, reference, shares, adjacent, closed, residuals = london_comparisons(london)
    fig = canvas(168)
    heading(fig, 'a', 'Three-station totals and composition', 3, 163)
    heading(fig, 'b', 'Adjacent stations on comparison Sundays', 100, 163)
    heading(fig, 'c', 'Reference-day variation and baseline sensitivity', 3, 90)

    composition = axes(fig, 23, 111, 71, 33)
    for i, (near, shut) in enumerate(zip(adjacent, closed, strict=True)):
        composition.barh(i, near/1000, height=.46, color=COMPOSITION_BLUE, edgecolor='white', linewidth=.45)
        composition.barh(i, shut/1000, left=near/1000, height=.46, color=COMPOSITION_RED, edgecolor='white', linewidth=.45)
        composition.text(near/2000, i, f'{near:,.0f} · {100*near/(near+shut):.1f}%',
                         color='#111111', weight='bold', ha='center', va='center', size=6.85)
        composition.text((near+shut/2)/1000, i, f'{shut:,.0f}',
                         color='#111111', ha='center', va='center', size=6.5)
        composition.text((near+shut)/1000+.32, i, f'{near+shut:,.0f}',
                         color='black', ha='left', va='center', size=6.8, weight='bold')
    composition.set(xlim=(0, 21.9), xticks=[0, 5, 10, 15, 20], ylim=(1.57, -.57), yticks=[0, 1],
                    yticklabels=['Comparison\nbaseline', 'Flood day'], xlabel='Daily station entries (thousands)')
    legend(fig, [Patch(facecolor=COMPOSITION_BLUE, label='Wood Green + Manor House'),
                 Patch(facecolor=COMPOSITION_RED, label='Turnpike Lane')], 51, 152)

    sunday_strip(axes(fig, 107, 131, 67, 15), reference/1000, adjacent[0]/1000, adjacent[1]/1000,
                 'Adjacent-station entries (thousands)', (10.4, 14.55), [11, 12, 13, 14])
    adjacent_share = [100 * a/(a+c) for a, c in zip(adjacent, closed, strict=True)]
    sunday_strip(axes(fig, 107, 102, 67, 15), shares, *adjacent_share,
                 'Adjacent-station share (%)', (64, 74.3), [64, 66, 68, 70, 72, 74])
    legend(fig, [Line2D([], [], color='#898989', marker='o', ls='none', markersize=3.2, label='13 comparison Sundays'),
                 Line2D([], [], color=BLUE, marker='D', ls='none', markersize=3.5, label='Baseline'),
                 Line2D([], [], color=RED, marker='o', ls='none', markersize=3.5, label='Flood day')], 139, 152)

    plot_london_sensitivity(fig, results, residuals)
    save(fig, output, 'london')


def plot_london_sensitivity(fig, results, residuals):
    specs = ['main', 'drier', 'within_six_weeks', 'median', 'step4_only']
    values = results.delta.unstack('specification').loc[LONDON_SCOPES, specs].to_numpy().T
    assert (values < 0).all() and np.round(values[0]).tolist() == [-2034, -423, -755, -1177, -3211]
    x = np.arange(len(LONDON_SCOPES))
    left, width = 32, 140
    violins = axes(fig, left, 55, width, 27)
    zero(violins)
    densities = violins.violinplot(residuals, positions=x, widths=.67,
                                    showmeans=False, showmedians=False, showextrema=False)
    for shape in densities['bodies']:
        shape.set(facecolor='#e8f2f9', edgecolor='#7894aa', linewidth=.78, alpha=1, zorder=2)
    for i, residual in enumerate(residuals):
        jitter = np.resize([-.08, .06, -.035, .1, -.12], len(residual))
        violins.scatter(i + jitter, np.sort(residual), s=7.4, color='#7790a3',
                        alpha=.77, edgecolors='none', zorder=3)
        q1, median, q3 = np.quantile(residual, [.25, .5, .75])
        violins.hlines([q1, q3], i-.16, i+.16, color='#57768e', linestyle=DOT, linewidth=.65, zorder=4)
        violins.hlines(median, i-.19, i+.19, color='#37566d', linewidth=.85, zorder=4)
    violins.scatter(x, values[0], s=24, color=RED, edgecolor='white', linewidth=.48, zorder=5)
    violins.set(xlim=(-.5, 4.5), ylim=(-3700, 3650), xticks=[], yticks=[-3000, 0, 3000],
                ylabel='Entry difference (trips)')
    violins.yaxis.set_major_formatter(FuncFormatter(fmt))
    legend(fig, [Patch(facecolor='#e8f2f9', edgecolor='#7894aa', linewidth=.7, label='13 reference Sundays'),
                 Line2D([], [], color=RED, marker='o', ls='none', markersize=3.8, label='Flood day vs main baseline')], 126, 85)

    matrix = axes(fig, left, 18, width, 34)
    cmap = LinearSegmentedColormap.from_list('london_loss', REFERENCE_HEATMAP)
    mapper = matrix.imshow(values, cmap=cmap, norm=Normalize(-4000, 0), aspect='auto', interpolation='none')
    rgb = mapper.to_rgba(values)[..., :3]
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = linear @ [.2126, .7152, .0722]
    for (row, col), value in np.ndenumerate(values):
        matrix.text(col, row, signed(value), ha='center', va='center', size=7,
                    color='white' if luminance[row, col] < .179 else 'black')
    matrix.set(xticks=x, xticklabels=['Turnpike Lane', 'Wood Green', 'Manor House', 'Adjacent stations', 'Corridor total'],
               yticks=range(5), yticklabels=['Main mean', 'Drier Sundays', 'Within 6 weeks', 'Median', 'After 19 July'])
    matrix.set_xticks(np.arange(-.5, 5), minor=True)
    matrix.set_yticks(np.arange(-.5, 5), minor=True)
    matrix.grid(which='minor', color='white', linewidth=.68)
    matrix.tick_params(which='minor', bottom=False, left=False)
    cax = fig.add_axes((55/WIDTH, 9/168, 97/WIDTH, 2.45/168))
    bar = fig.colorbar(mapper, cax=cax, orientation='horizontal',
                       ticks=[-4000, -3000, -2000, -1000, 0], format=FuncFormatter(fmt))
    bar.set_label('Flood-day entries minus baseline (trips)', labelpad=1.4)
    bar.ax.tick_params(length=2.3, width=.65, labelsize=6.4)
    bar.outline.set_linewidth(.58)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seoul_hourly', type=Path)
    parser.add_argument('seoul_daily', type=Path)
    parser.add_argument('london', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 7,
                         'xtick.labelsize': 6.75, 'ytick.labelsize': 6.75,
                         'legend.fontsize': 6.65, 'pdf.fonttype': 42})
    seoul_2022(args.seoul_hourly, args.output)
    plt.rcParams.update({'xtick.labelsize': 6.65, 'ytick.labelsize': 6.65, 'legend.fontsize': 6.5})
    plot_seoul(args.seoul_daily, args.seoul_hourly / 'seoul_daily_OA12914_snapshot.parquet', args.output)
    plot_london(args.london, args.output)
