from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.stats import t

parser = argparse.ArgumentParser()
parser.add_argument("work_dir", type=Path)
parser.add_argument("--primary-only", action="store_true")
args = parser.parse_args()
OUT = args.work_dir
panel = pd.read_csv(OUT / "origin_event_panel.csv", parse_dates=["date"])
archive = OUT
for definition in ("main", "strict"):
    events = pd.read_csv(archive / f"city_day_process_{definition}.csv", parse_dates=["date"])
    onset = events.groupby("process_id").date.min()
    mask = panel.definition == definition
    panel.loc[mask, "process_day_age"] = (panel.loc[mask, "date"] - panel.loc[mask, "process"].map(onset)).dt.days
panel["log_flow_change"] = 100*np.log1p(panel.flow_change/100)
panel["other_storm_share"] = panel.other_storm_share.clip(lower=0)
BASE_CONTROLS = ["rain", "peak", "nearby_dose", "nearest_km", "other_storm_share"]
PERIOD = {0: "2023–2024", 1: "2025"}


def factor(s):
    return pd.factorize(s, sort=True)[0]


def group_sum(data, group):
    sums = np.zeros((group.max()+1, data.shape[1]))
    np.add.at(sums, group, data)
    return sums


def spline(series):
    x = np.asarray(series, dtype=float)
    knots = np.unique(np.round(np.quantile(x, [0, .25, .60, 1]), 8))
    if len(knots) < 2:
        return np.empty((len(x), 0))
    return CubicSpline(knots, np.eye(len(knots)), bc_type="natural")(x)[:, 1:]


def curate(data):
    groups = data.groupby("stratum")["network"].agg(["size", "min", "max"])
    groups = groups[(groups["size"] >= 2) & ((groups["max"] - groups["min"]) > 1e-8)]
    return data.loc[data.stratum.isin(groups.index)].copy()


def fit(d, outcome, exposures, extra=()):
    keep = d.dropna(subset=[outcome, *exposures, *BASE_CONTROLS, *extra])
    keep = curate(keep)
    origin = factor(keep.city_id)
    eventday = factor(keep.stratum)
    event = factor(keep.process)
    weights = 1. / np.bincount(event)[event]
    columns = [keep[outcome].to_numpy()] + [10*keep[v].to_numpy() for v in exposures]
    mats = [np.column_stack(columns)]
    for name in [*BASE_CONTROLS, *extra]:
        vals = keep[name]
        mats.append(spline(np.log1p(vals) if name in {"rain", "peak", "nearest_km"} else vals))
    residual = np.column_stack(mats)
    g1, g2 = max(origin)+1, max(event)+1
    e_count = max(eventday)+1
    incidence = coo_matrix((np.ones(2*len(origin)), (np.tile(np.arange(len(origin)), 2),
                           np.concatenate([origin, g1+eventday])))).tocsr()
    n_components, component = connected_components(incidence.T @ incidence, directed=False)
    _, reference = np.unique(component, return_index=True)
    selected = np.ones(incidence.shape[1], dtype=bool)
    selected[reference] = False
    design = incidence[:, selected]
    weighted_design = design.multiply(weights[:, None])
    effects = spsolve((design.T @ weighted_design).tocsc(), weighted_design.T @ residual)
    residual -= design @ effects
    normal_error = np.abs(weighted_design.T @ residual).max(axis=0) / np.maximum(1, np.abs(residual).max(axis=0))
    assert normal_error.max() < 1e-8, normal_error
    fe_rank = selected.sum()
    y, x = residual[:, 0], residual[:, 1:]
    xw = x * np.sqrt(weights[:, None])
    coef, _, rank, _ = np.linalg.lstsq(xw, y*np.sqrt(weights), rcond=None)
    assert rank >= len(exposures)
    assert np.linalg.matrix_rank(xw[:, :len(exposures)]) == len(exposures)
    errors = y - x @ coef
    score = x * (weights*errors)[:, None]
    n = len(y)
    bread = np.linalg.pinv(xw.T @ xw)
    meat = np.zeros_like(bread)
    for group, sign in [(origin, 1), (event, 1), (factor(origin*g2+event), -1)]:
        grouped = group_sum(score, group)
        ng = len(grouped)
        correction = ng/(ng-1) * (n-1)/(n-rank-fe_rank)
        meat += sign * correction * grouped.T @ grouped
    var = np.diag(bread @ meat @ bread)[:len(exposures)]
    if np.any(var <= 0.):
        raise ValueError(f"Nonpositive two-way clustered variance: {var}, {exposures}, {len(y)}, {coef[:len(exposures)]}")
    se = np.sqrt(var)
    df = min(g1, g2)-1
    crit = t.ppf(.975, df)
    r2 = 1 - np.dot(weights, errors**2)/np.dot(weights, y**2)
    return [dict(outcome=outcome, term=name, estimate=coef[i], se=se[i],
                 low=coef[i]-crit*se[i], high=coef[i]+crit*se[i], p=2*t.sf(abs(coef[i]/se[i]), df),
                 n=n, origins=g1, processes=g2, process_days=e_count, within_r2=r2,
                 connectivity_components=g1+e_count-fe_rank)
            for i, name in enumerate(exposures)]


def sample(definition, radius, phase):
    return panel[(panel.definition == definition) & (panel.phase == phase) & (panel.nearest_km <= radius)]


results, samples = [], []
for phase, period in PERIOD.items():
    main = sample("main", 500, phase)
    specs = [
        ("OD only", main, ["network"], []),
        ("Geography only", main, ["geo"], []),
        ("Main", main, ["network", "geo"], []),
        ("Nearest city comparator", main, ["network", "nearest"], []),
        ("Positive observed exposure only", main[main.network > 0], ["network", "geo"], []),
        ("Strict event definition", sample("strict", 500, phase), ["network", "geo"], []),
        ("350 km radius", sample("main", 350, phase), ["network", "geo"], []),
        ("750 km radius", sample("main", 750, phase), ["network", "geo"], []),
        ("Local rain <10 mm and peak <6 mm", main[(main.rain < 10) & (main.peak < 6)], ["network", "geo"], []),
        ("Control weighted destination intensity", main, ["network", "geo"], ["network_dose"]),
        ("Exclude largest process", main[main.process != main.process.value_counts().idxmax()], ["network", "geo"], []),
    ]
    if args.primary_only:
        specs = [spec for spec in specs if spec[0] == "Main"]
    for name, rows, terms, extra in specs:
        print(phase, name, flush=True)
        for r in fit(rows, "flow_change", terms, extra):
            results.append(dict(period=period, phase=phase, specification=name, **r))
    if args.primary_only:
        samples.append(curate(main))
        continue
    for r in fit(main, "log_flow_change", ["network", "geo"]):
        results.append(dict(period=period, phase=phase, specification="Log flow ratio", **r))
    anchor = curate(main)
    samples.append(anchor)
    pre = anchor[anchor.process_day_age < 7]
    for name, limited in [
        ("Matched leads", pre.dropna(subset=["lead7", "lead14"])),
        ("Matched leads, low prior network rain",
         pre[(pre.lead7_footprint_rain == 0) & (pre.lead14_footprint_rain == 0)
                & (pre.lead7_network_rain < .05) & (pre.lead14_network_rain < .05)]
         .dropna(subset=["lead7", "lead14"])),
    ]:
        for outcome in ["lead14", "lead7", "flow_change"]:
            for r in fit(limited, outcome, ["network", "geo"]):
                results.append(dict(period=period, phase=phase, specification=name, **r))

out = pd.DataFrame(results)
out.to_csv(OUT / "estimates.csv", index=False, float_format="%.9g")
main = pd.concat(samples, ignore_index=True)
main.to_csv(OUT / "main_analysis_sample.csv", index=False, float_format="%.9g")
main = main.assign(diff_pp=100*(main.network-main.geo))
summary = main.groupby("phase").agg(
    n=("city_id", "size"), origins=("city_id", "nunique"), events=("process", "nunique"),
    process_days=("stratum", "nunique"), positive_od=("network", lambda s: (s>0).sum()),
    min_expo=("network", "min"), median_expo=("network", "median"), p90_expo=("network", lambda s: s.quantile(.9)),
    p95_expo=("network", lambda s: s.quantile(.95)), max_expo=("network", "max"),
    mean_expo=("network", "mean"), mean_geo=("geo", "mean"), mean_gap_pp=("diff_pp", "mean"))
summary.to_csv(OUT / "sample_summary.csv")
