from pathlib import Path

from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from statistical_panels import PERIODS, YEAR_COLORS, YEAR_LABELS, bars, number_tick


def resample_joint(tables):
    groups = pd.read_csv(tables / 'figure_1a_process_rates.csv').query('definition == "main"')
    draws = {}
    for period in PERIODS:
        values = groups.loc[groups.period.eq(period)].sort_values('process').both.to_numpy()
        rng = np.random.default_rng(20261125)
        index = rng.integers(len(values), size=(3000, len(values)))
        draws[period] = values[index].mean(axis=1)
    return draws


def resample_offset(tables):
    records = pd.read_csv(tables / "event_city_day_source.csv", usecols=['definition', 'period', 'process', 'opportunity',
                                           'outflow_change', 'low_flow_change'])
    records['offset'] = records.low_flow_change - records.opportunity * records.outflow_change
    rng = np.random.default_rng(20261119)
    draws = {}
    for (definition, period), group in records.groupby(['definition', 'period'], sort=True):
        supported = group[group.opportunity.between(.05, .95)]
        # The archived code advances one generator through both support rules and all definitions.
        for support, sample in [('all', group), ('both_groups_5pct', supported)]:
            values = sample.groupby('process', sort=True).offset.mean().to_numpy()
            index = rng.integers(len(values), size=(3000, len(values)))
            if definition == 'main' and support == 'all':
                draws[period] = values[index].mean(axis=1)
    return draws


def preview_panel(ax, data, distributions, labels, ylabel, ticks, upper, decimals, suffix, rng):
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set(linewidth=.8, color='black')
    ax.tick_params(direction='out', length=2.5, width=.75, pad=3, colors='black')
    bars(ax, data, labels, ylabel, ticks, upper, decimals, suffix)
    ax.yaxis.set_major_formatter(FuncFormatter(number_tick))

    for j, (period, color) in enumerate(zip(PERIODS, YEAR_COLORS, strict=True)):
        full = distributions[period]
        assert len(full) == 3000
        np.testing.assert_allclose(np.quantile(full, [.025, .975]),
                                   data.loc[period, ['low', 'high']].to_numpy(dtype=float),
                                   atol=1e-12, rtol=0)
        displayed = full[rng.choice(len(full), size=140, replace=False)] * 100
        x = j - .103 + rng.uniform(-.036, .036, size=len(displayed))
        ax.scatter(x, displayed, s=6, color=color, alpha=.24, edgecolors='none', zorder=2.6)
        ax.texts[j].xy = (j, max(float(data.loc[period, 'high']) * 100, displayed.max()))
        assert displayed.min() > 0 and displayed.max() < upper


def draw_bootstrap_bars(a, b, joint, offset, tables):
    rng = np.random.default_rng(20261127)
    preview_panel(a, joint, resample_joint(tables),
                  [f'{year}\n{n} processes' for year, n in zip(YEAR_LABELS, joint.processes, strict=True)],
                  'Share of origin-days (%)', [0, 10, 20, 30, 40], 43, 1, '%', rng)
    preview_panel(b, offset, resample_offset(tables), YEAR_LABELS,
                  'Flow offset (pp of baseline outflow)', [0, .2, .4, .6, .8], .83, 2, '', rng)
