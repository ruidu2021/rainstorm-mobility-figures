from pathlib import Path
from datetime import date, timedelta
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source_data"
EVENT = date(2023, 9, 29)
FRIDAYS = [EVENT - timedelta(days=7*i) for i in range(1, 9)]
SATURDAYS = [d + timedelta(days=1) for d in FRIDAYS]
DATES = sorted(FRIDAYS + SATURDAYS + [EVENT,EVENT + timedelta(days=1)])
TIMEZONE = "America/New_York"
PHASES = [
    ("Friday early morning", EVENT, 6, 9, FRIDAYS),  # a timing diagnostic, not assumed untreated
    ("Friday reduced service", EVENT, 12, 18, FRIDAYS),
    ("Saturday after restoration", EVENT + timedelta(days=1), 6, 12, SATURDAYS),
]
ALTERNATIVE_DISTANCES = (750,1000,1250)
N_IDS = [f"N{i:02}" for i in range(2,10)]
D_IDS = [f"B{i:02}" for i in range(14,24)]

stations = pd.read_csv(SOURCE/"mta_station_gtfs_crosswalk.csv")
stations = stations.set_index("gtfs_stop_id")
assert not stations.index.duplicated().any()

def read_weather():
    weather = []
    for station in ("USW00094728","USW00094789"):
        d = pd.read_csv(SOURCE/f"{station}_ghcn_daily.csv.gz", header=None, low_memory=False,
                        names=["station","date","element","value","measurement","quality","source","time"], dtype={"date":str,"quality":str})
        d = d[d.element.eq("PRCP") & d.quality.isna() & d.value.ge(0)].copy()
        d["date"] = pd.to_datetime(d.date, format="%Y%m%d").dt.date
        d = d.loc[d.date.isin(DATES),["date","value"]].rename(columns={"value":station})
        d[station] = d[station]/10
        weather.append(d.set_index("date"))
    data = pd.concat(weather,axis=1).reindex(DATES)
    assert data.notna().all().all()
    data["labour_day_weekend"] = data.index.isin([date(2023,9,1),date(2023,9,2)])
    data["reference_eligible"] = data.iloc[:,:2].max(axis=1).lt(10) & ~data.labour_day_weekend
    data.to_csv(HERE/"weather_and_eligibility.csv",index_label="date")
    return data

def read_entries():
    frames = []
    for day in DATES:
        p = pd.read_csv(SOURCE/f"nyc_subway_entries_{day}.csv")
        p["time"] = pd.to_datetime(p.transit_timestamp)
        p["hour"] = p.time.dt.hour
        p["day"] = day
        frames.append(p[["day","hour","station_complex_id","borough","estimated_entries"]])
    e = pd.concat(frames, ignore_index=True)
    assert not e.duplicated(["day","hour","station_complex_id"]).any()
    return e

def read_departures():
    linked = set(N_IDS+D_IDS)
    frames = []
    for name in sorted(SOURCE.glob("nyc_subway_stop_events_*.parquet")):
        d = pd.read_parquet(name)
        d["base_stop"] = d.stop_id.str.replace(r"[NS]$","",regex=True)
        d = d[d.base_stop.isin(linked)].copy()
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    assert d.event.eq("departed").all()
    d = d.sort_values("departed_at").drop_duplicates(["trip_uid","stop_id"],keep="last").copy()
    d["local"] = pd.to_datetime(d.departed_at,utc=True).dt.tz_convert(TIMEZONE)
    d["day"] = d.local.dt.date
    d["hour"] = d.local.dt.hour
    d = d[d.day.isin(DATES)]
    return d

def geometry():
    z = stations.loc[N_IDS+D_IDS, ["stop_name","complex_id","daytime_routes","gtfs_latitude","gtfs_longitude"]].copy()
    z["designated_route"] = ["N"]*len(N_IDS)+["D"]*len(D_IDS)
    assert z.daytime_routes.eq(z.designated_route).all()
    z["shared_complex"] = z.complex_id.duplicated(keep=False)
    n = z.loc[z.designated_route.eq("N") & ~z.shared_complex]
    lat1,lon1 = np.radians(z.gtfs_latitude.to_numpy()),np.radians(z.gtfs_longitude.to_numpy())
    lat2,lon2 = np.radians(n.gtfs_latitude.to_numpy()),np.radians(n.gtfs_longitude.to_numpy())
    sinlat = np.sin((lat1[:,None]-lat2)/2)
    sinlon = np.sin((lon1[:,None]-lon2)/2)
    dist = 2*6371000*np.arcsin(np.sqrt(sinlat**2+np.cos(lat1[:,None])*np.cos(lat2)*sinlon**2))
    z["nearest_n_m"] = dist.min(axis=1)
    z["closest_n"] = n.index.to_numpy()[dist.argmin(axis=1)]
    for r in ALTERNATIVE_DISTANCES:
        z[f"included_{r}"] = ~z.shared_complex & (z.designated_route.eq("N") | z.nearest_n_m.le(r))
    z.to_csv(HERE/"station_groups.csv",index_label="gtfs_stop_id")
    return z

def hourly_table(g, entries, operations, weather):
    all_ids = g.complex_id.to_list()
    rows = pd.MultiIndex.from_product([DATES,range(24)],names=["day","hour"])
    bits = []
    for route in ("N","D"):
        group = g[g.designated_route.eq(route)]
        complex_ids = group.complex_id.to_list()
        e = entries[entries.station_complex_id.isin(complex_ids)].pivot(
            index=["day","hour"], columns="station_complex_id", values="estimated_entries")
        e = e.reindex(index=rows,columns=complex_ids)
        k = operations[operations.base_stop.isin(group.index) & operations.route_id.eq(route)]
        unexpected = operations[operations.base_stop.isin(group.index) & operations.route_id.ne(route)]
        dep = k.groupby(["day","hour"]).size().reindex(rows,fill_value=0)
        alt_dep = unexpected.groupby(["day","hour"]).size().reindex(rows,fill_value=0)
        filled = e.copy()
        for event, reference in [(EVENT, FRIDAYS),(EVENT+timedelta(days=1),SATURDAYS)]:
            keep=[day for day in reference if weather.loc[day,"reference_eligible"]]
            cap=e.loc[(keep,slice(None)),:].groupby(level="hour").max()
            filled.loc[event]=e.loc[event].fillna(cap).to_numpy()
        bits.append(pd.DataFrame({route:e.fillna(0).sum(axis=1),
                                  f"{route}_fill":filled.sum(axis=1,min_count=len(complex_ids)),
                                  f"{route}_observed_stations":e.notna().sum(axis=1),
                                  f"{route}_departures":dep,
                                  f"{route}_other_route_departures":alt_dep}))
    network = entries[~entries.station_complex_id.isin(all_ids)].groupby(["day","hour"]).estimated_entries.sum()
    borough = entries[~entries.station_complex_id.isin(all_ids) & entries.borough.eq("Brooklyn")].groupby(
        ["day","hour"]).estimated_entries.sum()
    panel = pd.concat([*bits,network.rename("network"),borough.rename("brooklyn")],axis=1)
    return panel

def quantiles(x):
    return np.quantile(x,[.025,.975])

def phase_statistics(panel, weather, radius):
    records=[]
    days=[]
    for phase,target,start,end,reference in PHASES:
        data=panel.loc[(slice(None),list(range(start,end)),),:].groupby(level="day").sum(min_count=1)

        chosen=[a for a in reference if weather.loc[a,"reference_eligible"]]
        assert len(chosen)>=4
        observed=data.loc[target]
        baseline=data.loc[chosen]
        for route in ("N","D"):
            assert (baseline[f"{route}_observed_stations"] == data[f"{route}_observed_stations"].max()).all()
        rng=np.random.default_rng(20261125)
        indices=rng.integers(len(chosen),size=(5000,len(chosen)))
        for name in ("N","D","combined","D share","N departures","D departures"):
            if name=="combined":
                vals=(baseline.N+baseline.D).to_numpy()
                actual=observed.N+observed.D
            elif name=="D share":
                ds=baseline.D.to_numpy()
                ns=baseline.N.to_numpy()
                actual=100*observed.D/(observed.N+observed.D)
                vals=None
            else:
                col=name.replace(" ","_")
                vals=baseline[col].to_numpy()
                actual=observed[col]
            if name=="D share":
                expected=100*ds.mean()/(ds+ns).mean()
                boot=100*ds[indices].sum(axis=1)/(ds+ns)[indices].sum(axis=1)
                placebo=100*ds/(ds+ns) - 100*(ds.sum()-ds)/((ds+ns).sum()-ds-ns)
                value=actual-expected
                bound=quantiles(actual-boot)
            else:
                expected=vals.mean()
                boot=vals[indices].mean(axis=1)
                placebo=100*(vals/((vals.sum()-vals)/(len(vals)-1))-1)
                value=100*(actual/expected-1)
                bound=quantiles(100*(actual/boot-1))
            row=dict(radius_m=radius,phase=phase,service_date=target,hour_start=start,hour_end=end,
                     n_reference=len(chosen),measure=name,observed=actual,reference_mean=expected,
                     absolute_change=actual-expected,change=value,lower=bound[0],upper=bound[1],
                     placebo_min=placebo.min(),placebo_max=placebo.max())
            if name in ("N","D","combined"):
                for comp in ("network","brooklyn"):
                    scale=observed[comp]/baseline[comp].mean()
                    row[f"{comp}_adjusted_change_pct"]=100*(actual/(expected*scale)-1)
            if name in ("N","D","combined","D share"):
                nf, df = observed.N_fill, observed.D_fill
                filled = {"N":nf,"D":df,"combined":nf+df,"D share":100*df/(nf+df)}[name]
                row["baseline_max_fill_observed"]=filled
                row["baseline_max_fill_change"]=filled-expected if name=="D share" else 100*(filled/expected-1)
                counts=["N","D"] if name in ("combined","D share") else [name]
                row["missing_station_hours"]=sum(
                    int(data[f"{route}_observed_stations"].max()-observed[f"{route}_observed_stations"])
                    for route in counts)
            records.append(row)
        for day in chosen:
            row={"radius_m":radius,"phase":phase,"reference_day":day}
            row.update(data.loc[day].to_dict())
            days.append(row)
    return records,days

weather = read_weather()
entries = read_entries()
operations = read_departures()
groups = geometry()
snapshots,baseline_days=[],[]
for radius in ALTERNATIVE_DISTANCES:
    g=groups.loc[groups[f"included_{radius}"]]
    assert len(g[g.designated_route.eq("D")])>=2
    assert not g.complex_id.duplicated().any()
    panel=hourly_table(g,entries,operations,weather)
    r,d=phase_statistics(panel,weather,radius)
    snapshots.extend(r)
    baseline_days.extend(d)
    if radius==1000:
        panel.to_csv(HERE/"hourly_groups_1000m.csv")
        cover=[]
        for target,refs in [(EVENT,FRIDAYS),(EVENT+timedelta(days=1),SATURDAYS)]:
            keep=[day for day in refs if weather.loc[day,"reference_eligible"]]
            baseline=panel.loc[(keep,slice(None)),:].groupby(level="hour").mean()
            actual=panel.loc[target]
            for hour in range(6,23):
                for route in ("N","D"):
                    cover.append(dict(date=target,hour=hour,route=route,
                        entries=actual.loc[hour,route],baseline_entries=baseline.loc[hour,route],
                        departures=actual.loc[hour,f"{route}_departures"],
                        missing= int(g.designated_route.eq(route).sum()-actual.loc[hour,f"{route}_observed_stations"]),
                        baseline_departures=baseline.loc[hour,f"{route}_departures"]))
        pd.DataFrame(cover).to_csv(HERE/"figure_hourly.csv",index=False)
        selected=g[["stop_name","designated_route","complex_id","nearest_n_m"]]
        print(selected.to_string(),flush=True)
summary=pd.DataFrame(snapshots)
summary.to_csv(HERE/"phase_estimates.csv",index=False)
pd.DataFrame(baseline_days).to_csv(HERE/"phase_baseline_days.csv",index=False)
print(weather.to_string(),flush=True)
cols=["phase","n_reference","measure","observed","reference_mean","change","lower","upper",
      "placebo_min","placebo_max","network_adjusted_change_pct","brooklyn_adjusted_change_pct","baseline_max_fill_change","missing_station_hours"]
print(summary.loc[summary.radius_m.eq(1000),cols].round(2).to_string(index=False),flush=True)
