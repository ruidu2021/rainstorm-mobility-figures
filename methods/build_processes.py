import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from inputs import DEFINITIONS, directories, great_circle, read_cities, read_weather

source, out = directories()
centres = read_cities(source).dropna(subset=["process_lon","process_lat"])
weather = read_weather(source, centres.index)
distance = great_circle(centres.process_lon.to_numpy(), centres.process_lat.to_numpy())
city_index = pd.Series(np.arange(len(centres)), index=centres.index)
weather["city_index"] = weather.city_id.map(city_index)
weather["year"] = weather.date.dt.year


def build(label, total, hourly, spatial, temporal):
    # IDs depend only on measured rain, date, and distance between city centroids.
    w = weather.loc[(weather.rain_sum_mm >= total) | (weather.max_1h_rain_mm >= hourly)].copy()
    w = w.sort_values(["date", "city_id"]).reset_index(drop=True)
    by_date = {date: group.index.to_numpy() for date, group in w.groupby("date")}
    city = w.city_index.to_numpy()
    source, target = [], []
    for date, current in by_date.items():
        near = distance[np.ix_(city[current], city[current])]
        left, right = np.where(np.triu(near <= spatial, k=1))
        source.extend(current[left])
        target.extend(current[right])
        nxt = by_date.get(date + pd.Timedelta(days=1))
        if nxt is not None:
            left, right = np.where(distance[np.ix_(city[current], city[nxt])] <= temporal)
            source.extend(current[left])
            target.extend(nxt[right])
    graph = coo_matrix((np.ones(len(source), dtype=bool), (source, target)), shape=(len(w), len(w)))
    _, process = connected_components(graph, directed=False)
    w["process_id"] = process + 1
    summary = w.groupby("process_id").agg(start=("date", "min"), end=("date", "max"),
        cities=("city_id", "nunique"), city_days=("city_id", "size"),
        peak_rain_mm=("rain_sum_mm", "max"), peak_hour_mm=("max_1h_rain_mm", "max")).reset_index()
    summary["duration_days"] = (summary.end - summary.start).dt.days + 1
    summary["cross_city"] = summary.cities >= 2
    w = w.merge(summary[["process_id", "cross_city"]], on="process_id", validate="many_to_one")
    w.drop(columns="city_index").to_csv(out / f"city_day_process_{label}.csv", index=False)
    summary.to_csv(out / f"process_catalogue_{label}.csv", index=False)
    print(label, len(w), len(summary), "cross-city:", summary.cross_city.sum(),
          "max duration:", summary.duration_days.max(), "max cities:", summary.cities.max())


for definition in DEFINITIONS:
    build(*definition)
