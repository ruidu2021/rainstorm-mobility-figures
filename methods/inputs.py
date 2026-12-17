from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

DATES = pd.date_range("2023-01-01", "2025-12-31")
DEFINITIONS = (("main", 25, 12, 250, 150), ("strict", 35, 16, 200, 100))


def directories():
    parser = ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("work_dir", type=Path)
    paths = parser.parse_args()
    paths.work_dir.mkdir(parents=True, exist_ok=True)
    return paths.input_dir, paths.work_dir


def read_cities(folder):
    frame = pd.read_csv(folder / "cities.csv").set_index("city_id").sort_index()
    if not frame.index.is_unique:
        raise ValueError("cities.csv must contain unique city identifiers")
    return frame


def great_circle(lon, lat):
    if not np.isfinite(np.array([lon, lat])).all():
        raise ValueError("Coordinates must be finite")
    lon, lat = np.radians(lon), np.radians(lat)
    xyz = np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    return 6371 * 2 * np.arcsin(np.minimum(1, cdist(xyz, xyz) / 2))


def read_weather(folder, cities):
    columns = ["city_id", "date", "rain_sum_mm", "max_1h_rain_mm"]
    weather = pd.read_csv(folder / "rainfall.csv", usecols=columns, parse_dates=["date"])
    weather = weather.loc[weather.city_id.isin(cities) & weather.date.isin(DATES)].copy()
    if weather.duplicated(["date", "city_id"]).any():
        raise ValueError("rainfall.csv must have one record per city and day")
    return weather


def read_design(folder):
    cities = read_cities(folder).index.to_numpy()
    calendar = pd.read_csv(folder / "calendar.csv", parse_dates=["date"]).set_index("date").reindex(DATES)
    cal = calendar[["is_holiday_rest_day","is_makeup_workday"]]
    if not cal.isin([0,1]).all().all():
        raise ValueError("Both calendar indicators must be present for every date")
    regular = ~cal.eq(1).any(axis=1).to_numpy()
    weather = read_weather(folder, cities)
    rain, peak = [weather.pivot(index="date", columns="city_id", values=metric)
                  .reindex(index=DATES, columns=cities).to_numpy()
                  for metric in ("rain_sum_mm", "max_1h_rain_mm")]
    if not (np.isfinite(rain) & np.isfinite(peak) & (rain >= 0) & (peak >= 0)).all():
        raise ValueError("The study network requires complete nonnegative city-day rainfall")
    edges = pd.read_csv(folder / "edges.csv", usecols=["origin_code","destination_code"])
    if edges.duplicated().any() or not edges.isin(cities).all().all() or edges.origin_code.eq(edges.destination_code).any():
        raise ValueError("Directed links must be distinct, non-self edges between listed cities")
    with np.load(folder / "flows.npz", allow_pickle=False) as source:
        flow = source["canonical_flow"]
        observed = source["paired_mask"]
    if flow.shape != (len(DATES),len(edges)) or observed.shape != flow.shape or observed.dtype.kind != "b":
        raise ValueError("Flow and Boolean mask arrays must match calendar and edge order")
    flow = np.where(observed & np.isfinite(flow) & (flow >= 0), flow, np.nan)
    stable = np.isfinite(flow[DATES.year < 2025]).mean(axis=0) >= .99
    return cities, regular, rain, peak, edges.loc[stable].reset_index(drop=True), flow[:,stable]
