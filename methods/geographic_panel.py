import numpy as np
import pandas as pd

from inputs import DATES, DEFINITIONS, directories, great_circle, read_cities, read_design

source, OUT = directories()
BINS = [0, 100, 180, 260, 350, 450, 550, 675, 800, 950, 1100, 1300,
        1500, 1750, 2000, 2300, 2600, 3000, 3500, 4100, 4800, 7000]
CUTOFF = [pd.Timestamp("2023-04-01"), pd.Timestamp("2025-01-01")]
DAYS = pd.Series(np.arange(len(DATES)), index=DATES)
cities, regular, rain, peak, edges, flow = read_design(source)
flow = flow.astype(np.float32, copy=False)
positions = pd.Series(np.arange(len(cities)), index=cities)
coords = read_cities(source)
distance = great_circle(coords.comparison_lon.to_numpy(), coords.comparison_lat.to_numpy())
ring = np.digitize(distance, BINS[1:-1])
np.fill_diagonal(ring, -1)
targets = positions.loc[edges.destination_code].to_numpy()
origin_edges = edges.groupby("origin_code").indices
main_heavy = (rain >= 25) | (peak >= 12)


def build_weights():
    od = np.zeros((2, len(cities), len(cities)))
    geography = np.zeros_like(od)
    nearby = np.zeros_like(od)
    audit = []
    for i, key in enumerate(cities):
        cols = origin_edges.get(key, [])
        if len(cols) < 3:
            continue
        dst = targets[cols]
        for phase, stop in enumerate(CUTOFF):
            train = np.flatnonzero((DATES < stop) & regular & ~main_heavy[:, i])
            past = flow[np.ix_(train, cols)]
            valid = np.isfinite(past) & ~main_heavy[np.ix_(train, dst)]
            count = valid.sum(axis=0)
            if (count < 20).any():
                continue
            means = np.where(valid, past, 0).sum(axis=0, dtype=float) / count
            if means.sum() <= 0:
                continue
            w = means / means.sum()
            od[phase, i, dst] = w
            closest = np.argsort(distance[i])[1:len(dst)+1]
            nearby[phase, i, closest] = 1 / len(closest)
            g = geography[phase, i]
            allocations = []
            for band in np.unique(ring[i, dst]):
                pool = np.flatnonzero(ring[i] == band)
                slots = ring[i, dst] == band
                assert slots.sum() <= len(pool)
                g[pool] = w[slots].sum() / len(pool)
                allocations.append((slots.sum(), len(pool)))
            assert np.isclose(g.sum(), 1) and np.isclose(od[phase, i].sum(), 1)
            audit.append(dict(city_id=key, phase=phase, routes=len(dst), min_days=count.min(),
                              od_km=w @ distance[i, dst], geo_km=g @ distance[i],
                              same_dest_weight=g[dst].sum(),
                              fixed_rings=sum(k == n for k, n in allocations)))
    pd.DataFrame(audit).to_csv(OUT / "distance_balance.csv", index=False)
    return od, geography, nearby


def build_baseline(heavy):
    baseline = np.full((len(DATES), len(cities)), np.nan)
    outflow = np.full_like(baseline, np.nan)
    for i, key in enumerate(cities):
        cols = origin_edges.get(key, [])
        if len(cols) < 3:
            continue
        dst = targets[cols]
        f = flow[:, cols]
        outflow[:, i] = f.sum(axis=1, dtype=float)
        history_valid = regular[:, None] & ~heavy[:, i, None] & ~heavy[:, dst] & np.isfinite(f)
        vals = np.where(history_valid, f, 0)
        numerator = np.zeros_like(f, dtype=np.float64)
        denominator = np.zeros_like(f, dtype=np.int8)
        # Exclude both placebo weeks from the normal-day denominator.
        for week in range(3, 11):
            lag = week * 7
            numerator[lag:] += vals[:-lag]
            denominator[lag:] += history_valid[:-lag]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(denominator >= 4, numerator / denominator, np.nan).sum(axis=1)
        baseline[:, i] = np.where(mean > 0, mean, np.nan)
    return outflow, baseline


def footprint_panel(label, day_threshold, hour_threshold, od, geo, near):
    heavy = (rain >= day_threshold) | (peak >= hour_threshold)
    event = pd.read_csv(OUT / f"city_day_process_{label}.csv", parse_dates=["date"])
    event = event.loc[event.cross_city & event.city_id.isin(positions.index)].copy()
    cross_year = event.groupby("process_id").date.agg(["min", "max"])
    event = event.loc[~event.process_id.isin(cross_year.index[
        (cross_year["min"].dt.year < 2025) & (cross_year["max"].dt.year == 2025)])]
    event["idx"] = positions.loc[event.city_id].to_numpy()
    event["t"] = DAYS.loc[event.date].to_numpy()
    assert heavy[event.t, event.idx].all()
    outflow, baseline = build_baseline(heavy)
    adjacent = (distance > 0) & (distance <= 200)
    adjacent = adjacent / np.maximum(1, adjacent.sum(axis=1, keepdims=True))
    dose = np.log1p(np.maximum(rain/day_threshold, peak/hour_threshold))
    local_region = dose @ adjacent.T
    rows = []
    for (date, day), daily in event.groupby(["date", "t"]):
        if date < CUTOFF[0] or not regular[day]:
            continue
        phase = int(date >= CUTOFF[1])
        curr_nodes = daily.idx.to_numpy()
        nearest = distance[:, curr_nodes].argmin(axis=1)
        process_for_origin = daily.process_id.to_numpy()[nearest]
        nearest_km = distance[np.arange(len(cities)), curr_nodes[nearest]]
        for process, nodes in daily.groupby("process_id"):
            locs = nodes.idx.to_numpy()
            eligible = np.flatnonzero((process_for_origin == process) & (nearest_km <= 750)
                                      & ~heavy[day] & (od[phase].sum(axis=1) > .999)
                                      & np.isfinite(outflow[day]) & np.isfinite(baseline[day]))
            if len(eligible) < 2:
                continue
            w, g, k = (matrix[phase, eligible] for matrix in (od, geo, near))
            h = baseline[day, eligible]
            expo = w[:, locs].sum(axis=1)
            cov = g[:, locs].sum(axis=1)
            alternative = k[:, locs].sum(axis=1)
            assert np.all(expo >= 0) and np.all(cov >= 0)
            record = pd.DataFrame(dict(
                definition=label, phase=phase, process=process, date=date,
                stratum=f"{process}:{date:%Y-%m-%d}", city_id=cities[eligible],
                destination_count=len(locs), nearest_km=nearest_km[eligible],
                rain=rain[day, eligible], peak=peak[day, eligible],
                nearby_dose=local_region[day, eligible], network=expo, geo=cov, nearest=alternative,
                network_dose=w @ dose[day], other_storm_share=(w @ heavy[day]) - expo,
                flow_change=100*(outflow[day, eligible]/h - 1)))
            for lag in (7, 14):
                lead = day-lag
                # The leads represent flow on normal-calendar days with locally sub-threshold weather.
                valid = regular[lead] & ~heavy[lead, eligible] & np.isfinite(outflow[lead, eligible])
                record[f"lead{lag}"] = np.where(valid, 100*(outflow[lead, eligible]/h - 1), np.nan)
                record[f"lead{lag}_network_rain"] = w @ heavy[lead]
                record[f"lead{lag}_footprint_rain"] = heavy[lead, locs].mean()
            rows.append(record)
    panel = pd.concat(rows, ignore_index=True)
    assert not panel.duplicated(["city_id", "date"]).any()
    assert panel.network.between(0, 1.000001).all() and panel.geo.between(0, 1.000001).all()
    return panel



w, g, k = build_weights()
data = pd.concat([footprint_panel(label, rain_threshold, hour_threshold, w, g, k)
                  for label, rain_threshold, hour_threshold, _, _ in DEFINITIONS], ignore_index=True)
data.to_csv(OUT / "origin_event_panel.csv", index=False, float_format="%.9g")
print(f"{len(data)} origin-days across definitions and sample radii")
