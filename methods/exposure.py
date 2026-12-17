import numpy as np
import pandas as pd

from inputs import DATES, directories, read_design

source, out = directories()
dates = DATES
cities, regular, rain, peak, edges, flow = read_design(source)
positions = pd.Series(np.arange(len(cities)), index=cities)
edge_by_origin = edges.groupby("origin_code").indices
dest = positions.loc[edges.destination_code].to_numpy()
date_ids = pd.Series(np.arange(len(dates)), index=dates)
coverage = []
pieces = []
for label, rain_threshold, peak_threshold in [("main",25,12),("strict",35,16)]:
    event = pd.read_csv(out/f"city_day_process_{label}.csv",parse_dates=["date"])
    event = event.loc[event.cross_city & event.city_id.isin(cities)].copy()
    onset_year = event.groupby("process_id").date.min().dt.year
    ending_year = event.groupby("process_id").date.max().dt.year
    event["cross_split"] = event.process_id.isin(onset_year.index[(onset_year < 2025) & (ending_year == 2025)])
    score = np.maximum(rain/rain_threshold, peak/peak_threshold)
    heavy = score >= 1
    dose = np.log1p(score)
    rows = []
    exclusions = {}
    for x in event.itertuples(index=False):
        i, day = positions.loc[x.city_id], date_ids.loc[x.date]
        assert heavy[day,i]
        idx = edge_by_origin.get(x.city_id, np.array([], dtype=int))
        history = day - 7*np.arange(1,9)
        history = history[history >= 0]
        history = history[regular[history] & ~heavy[history,i]]
        if x.cross_split or not regular[day] or len(idx) < 3 or len(history) < 4:
            exclusions["calendar_history_or_roster"] = exclusions.get("calendar_history_or_roster",0)+1
            continue
        targets = dest[idx]
        past = flow[np.ix_(history,idx)]
        past = np.where(~heavy[np.ix_(history,targets)], past, np.nan)
        n = np.isfinite(past).sum(axis=0)
        baseline = np.divide(np.nansum(past,axis=0), n,
                             out=np.full(len(idx),np.nan), where=n>=4)
        actual = flow[day,idx]
        # Keep a fixed train-period roster, with complete matched data on each event day.
        if not (np.isfinite(baseline).all() and np.isfinite(actual).all()):
            exclusions["incomplete_matched_roster"] = exclusions.get("incomplete_matched_roster",0)+1
            continue
        base_total, actual_total = baseline.sum(), actual.sum()
        if min(base_total,actual_total) <= 0:
            exclusions["zero_outflow"] = exclusions.get("zero_outflow",0)+1
            continue
        low = ~heavy[day,targets]
        p0, p1 = baseline/base_total, actual/actual_total
        h = dose[day,targets]
        r0, r1 = p0@h, p1@h
        scale = base_total
        volume = (r0+r1)/2*(actual_total-base_total)/scale
        mix = (actual_total+base_total)/2*(r1-r0)/scale
        assert np.isclose((actual@h-baseline@h)/scale, volume+mix)
        rows.append(dict(definition=label, process=x.process_id, city=x.city_id, date=x.date,
            period="2025 holdout" if x.year==2025 else "2023-24 development",
            route_count=len(idx),
            origin_rain=x.rain_sum_mm, origin_peak=x.max_1h_rain_mm,
            opportunity=p0@low, weighted_coverage=1-p0@low,
            equal_destination_coverage=(~low).mean(), base_dose=r0, actual_dose=r1, dose_change=r1-r0,
            volume_component=volume, destination_component=mix, total_component=volume+mix,
            outflow_change=actual_total/scale-1,
            low_flow_change=(actual[low].sum()-baseline[low].sum())/scale,
            high_flow_change=(actual[~low].sum()-baseline[~low].sum())/scale,
            actual_total=actual_total, base_total=base_total,
            heavy_share_base=p0@~low, heavy_share_actual=p1@~low))
    coverage.append(dict(definition=label, source_event_city_days=len(event),
                         included=len(rows), **exclusions))
    pieces.extend(rows)
result = pd.DataFrame(pieces)
assert not result.duplicated(["definition","city","date"]).any()
assert np.allclose(result.low_flow_change+result.high_flow_change,result.outflow_change)
assert result.opportunity.between(-1e-10,1+1e-10).all()
result.to_csv(out/"event_city_day_source.csv",index=False)
pd.DataFrame(coverage).to_csv(out/"coverage_audit.csv",index=False)

print(f"{len(edges)} stable directed links and {len(result)} city-days across definitions")
