"""Input adapters for the local rail case archives."""
import csv
import json

import pandas as pd


EVENT = "2022-08-09"
FOCUS = {
    "Dongjak L4": {("4", "431")},
    "Express Bus Terminal L3": {("3", "329")},
    "Express Bus Terminal L7": {("7", "2736")},
}

SOUTH_2024 = "망월사 회룡 의정부 가능 녹양 양주 덕계 덕정".split()
NORTH_2024 = "지행 동두천중앙 보산 동두천 소요산 청산 전곡 연천".split()

STATIONS = {
    "closed_station": ["Turnpike Lane"],
    "north_alternative": ["Wood Green"],
    "south_alternative": ["Manor House"],
    "alternatives_total": ["Wood Green", "Manor House"],
    "three_station_corridor": ["Wood Green", "Turnpike Lane", "Manor House"],
    "north_second_station": ["Bounds Green"],
    "four_station_corridor": ["Bounds Green", "Wood Green", "Turnpike Lane", "Manor House"],
}

def load_hourly(path):
    observations = {}
    with path.open(encoding="cp949", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert header[7] == "06-07시간대" and header[21] == "20-21시간대"
        for row in reader:
            day, line, station = row[1:4]
            if row[5] != "승차" or not "2022-06-01" <= day <= "2022-10-31":
                continue
            key = (day, line, station)
            assert key not in observations
            observations[key] = [int(value) for value in row[7:22]]
    return observations


def load_daily(path):
    frame = pd.read_parquet(
        path, columns=["date", "line", "station", "board"]
    )
    frame = frame[
        frame.date.between("2022-06-01", "2022-10-31")
        | frame.date.between("2024-06-01", "2024-10-31")
    ].copy()
    frame["line"] = frame.line.astype(str)
    frame["station"] = frame.station.astype(str).str.split("(", regex=False).str[0].str.strip()
    assert not frame.duplicated(["date", "line", "station"]).loc[
        frame.line.isin(["경원선", "9호선", "9호선2~3단계", "3호선", "4호선", "7호선"])
        & frame.station.isin(SOUTH_2024 + NORTH_2024 + ["도봉산", "장암", "수락산"]
                            + ["노들", "흑석", "동작", "구반포", "신반포", "고속터미널", "사평"])
    ].any()
    return frame.pivot_table(index="date", columns=["line", "station"], values="board", aggfunc="sum")


def sum_entries(pivot, keys):
    selected = pivot.loc[:, sorted(keys)]
    return selected.sum(axis=1, min_count=selected.shape[1])


def load_london(source):
    ridership = pd.read_csv(source / "tfl_2021.csv", dtype={"TravelDate": str})
    ridership["TravelDate"] = pd.to_datetime(ridership.TravelDate, format="%Y%m%d")
    assert not ridership.duplicated(["TravelDate", "Station"]).any()
    archive = json.loads((source / "weather.json").read_text(encoding="utf-8"))["daily"]
    rain = pd.Series(archive["precipitation_sum"], index=pd.to_datetime(archive["time"]))
    entries = ridership.pivot(index="TravelDate", columns="Station", values="EntryTapCount").loc[rain.index]
    exits = ridership.pivot(index="TravelDate", columns="Station", values="ExitTapCount").loc[rain.index]
    return entries, exits, rain
