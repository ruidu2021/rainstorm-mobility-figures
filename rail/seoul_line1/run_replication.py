"""Compare two independently documented Seoul-area rail disruptions."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
FIRST = ROOT.parent / "seoul_line9"
EVENT_2024 = "2024-07-18"
EVENT_2022 = "2022-08-09"
SOUTH_2024 = "망월사 회룡 의정부 가능 녹양 양주 덕계 덕정".split()
NORTH_2024 = "지행 동두천중앙 보산 동두천 소요산 청산 전곡 연천".split()
SHARED_2022 = ["동작", "고속터미널"]


def rain_at(path):
    data = json.loads(path.read_text(encoding="utf-8"))["daily"]
    return pd.Series(data["precipitation_sum"], index=pd.to_datetime(data["time"]))


def comparison_dates(rain, event, threshold=10, prior=False):
    date = pd.Timestamp(event)
    take = (rain <= threshold) & (rain.index.dayofweek == date.dayofweek) & (rain.index != date)
    if prior:
        take &= rain.index < date
    dates = rain.index[take]
    excluded = pd.to_datetime(["2024-06-06", "2024-08-15", "2024-10-03"])
    return dates.difference(excluded).sort_values()


def summarize(values, event, days, reference=None):
    date = pd.Timestamp(event)
    assert len(days) >= 4 and values.reindex(days.append(pd.DatetimeIndex([date]))).notna().all()
    actual = int(values.loc[date])
    raw = values if reference is None else values / reference
    factor = 1 if reference is None else reference.loc[date]
    expected = raw.loc[days].mean() * factor
    placebo = raw.loc[days] - (raw.loc[days].sum() - raw.loc[days]) / (len(days) - 1)
    if reference is not None:
        placebo *= reference.loc[days]
    delta = actual - expected
    return {
        "actual": actual,
        "baseline": round(expected, 2),
        "delta": round(delta, 2),
        "pct": round(delta / expected * 100, 2),
        "n_days": len(days),
        "placebo_min": round(placebo.min(), 2),
        "placebo_max": round(placebo.max(), 2),
        "baseline_dates": " ".join(days.strftime("%Y-%m-%d")),
    }


def station_keys(lines, stations):
    return {(line, station) for line in lines for station in stations}


def load_daily():
    frame = pd.read_parquet(
        FIRST / "seoul_daily_OA12914_snapshot.parquet", columns=["date", "line", "station", "board"]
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


def run_daily(pivot, rains):
    north = station_keys(["경원선"], NORTH_2024)
    south = station_keys(["경원선"], SOUTH_2024)
    dobong_l1 = {("경원선", "도봉산")}
    dobong_l7 = {("7호선", "도봉산")}
    line9 = station_keys(["9호선"], ["노들", "흑석", "동작", "구반포", "신반포", "고속터미널", "사평"])
    assert line9 <= set(pivot.columns)
    line9_hubs = station_keys(["9호선"], SHARED_2022)
    alt_2022 = {("4호선", "동작"), ("3호선", "고속터미널"), ("7호선", "고속터미널")}
    groups = {
        EVENT_2024: {
            "Affected Line 1 interior 16": north | south,
            "Affected since first train 8": north,
            "Later affected inner 8": south,
            "Dobongsan Line 1 boundary": dobong_l1,
            "Alternative Dobongsan Line 7": dobong_l7,
            "Observed rail corridor total": north | south | dobong_l1 | dobong_l7,
            "Observed rail corridor total excluding boundary L1": north | south | dobong_l7,
            "Same hub total": dobong_l1 | dobong_l7,
            "Adjacent L7 Jangam": {("7호선", "장암")},
            "Adjacent L7 Suraksan": {("7호선", "수락산")},
        },
        EVENT_2022: {
            "Affected Line 9 interior 7": line9,
            "Alternative two interchanges": alt_2022,
            "Observed rail corridor total": line9 | alt_2022,
            "Same two hubs total": line9_hubs | alt_2022,
            "Dongjak Line 4": {("4호선", "동작")},
            "Express Bus Terminal Line 3": {("3호선", "고속터미널")},
            "Express Bus Terminal Line 7": {("7호선", "고속터미널")},
        },
    }
    scopes, records = [], []
    for event, sets in groups.items():
        for name, keys in sets.items():
            scopes.extend({"event": event, "series": name, "line": line, "station": station}
                          for line, station in sorted(keys))
            values = sum_entries(pivot, keys)
            next_day = str((pd.Timestamp(event) + pd.Timedelta(days=1)).date())
            for label, compare, threshold, prior in (
                ("main", event, 10, False), ("prior", event, 10, True),
                ("dry", event, 2, False), ("single_grid", event, 10, False),
                ("next_day", next_day, 10, False),
            ):
                weather = rains[event]
                if label == "single_grid" and event == EVENT_2024:
                    weather = rain_at(ROOT / "rain_dobong.json")
                days = comparison_dates(weather, compare, threshold, prior)
                records.append({"event": event, "date": compare, "series": name, "model": label,
                                **summarize(values, compare, days)})
    pd.DataFrame(scopes).to_csv(ROOT / "station_scope.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(records)


def run_hourly(daily, rain):
    frame = pd.read_csv(ROOT / "hourly_2024.csv", encoding="cp949", low_memory=False)
    frame.columns = frame.columns.str.strip()
    date, line, code, station, flow = frame.columns[1:6]
    hours = {h: frame.columns[h + 1] for h in range(6, 24)}
    assert hours[13].replace("시", "") == "13-14" and hours[20].replace("시", "") == "20-21"
    frame[date] = pd.to_datetime(frame[date])
    frame = frame[frame[flow].astype(str).str.strip().eq("승차")].copy()
    frame[line] = frame[line].astype(str).str.replace("호선", "", regex=False).str.strip()
    frame[station] = frame[station].str.strip()
    focus = frame[frame[line].eq("7") & frame[station].isin(["도봉산", "장암", "수락산"])]
    assert focus.groupby(station)[code].nunique().eq(1).all() and focus[station].nunique() == 3
    balanced_days = comparison_dates(rain, EVENT_2024).append(pd.DatetimeIndex([EVENT_2024]))
    ref = frame[~frame[station].isin(["도봉산", "장암", "수락산"]) & frame[date].isin(balanced_days)].copy()
    balanced = ref.groupby([line, code])[date].nunique()
    ref = ref.join(balanced.rename("days"), on=[line, code])
    ref = ref[ref["days"].eq(len(balanced_days))]
    assert not focus.duplicated([date, station]).any()
    print("Balanced network line-stations:", len(ref[[line, code]].drop_duplicates()))
    all_cols = frame.columns[6:]
    target = focus[focus[station].eq("도봉산")].set_index(date)
    hourly_full = target[all_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    official_daily = daily.loc[balanced_days, ("7호선", "도봉산")]
    divergence = (hourly_full.loc[balanced_days] - official_daily).rename("official_hourly_sum_minus_daily")
    print("Hourly/daily scope check:", divergence.loc[EVENT_2024], divergence.abs().max())
    divergence.to_csv(ROOT / "hourly_daily_source_check.csv", encoding="utf-8-sig", index_label="date")
    windows = {"earlier_10_12": (10, 12), "interrupted_13_17": (13, 17),
               "restored_18_21": (18, 21)}
    windows.update({f"hour_{h:02}": (h, h + 1) for h in range(6, 22)})
    output = []
    for name, part in focus.groupby(station):
        for window, (start, stop) in windows.items():
            cols = [hours[h] for h in range(start, stop)]
            values = part.set_index(date)[cols].sum(axis=1)
            network = ref.groupby(date)[cols].sum().sum(axis=1)
            same_line = ref[ref[line].eq("7")].groupby(date)[cols].sum().sum(axis=1)
            for model, cutoff, prior, control in (
                ("main", 10, False, None), ("prior", 10, True, None), ("dry", 2, False, None),
                ("network_adjusted", 10, False, network), ("same_line_adjusted", 10, False, same_line),
            ):
                output.append({"event": EVENT_2024, "station": name, "window": window, "model": model,
                               **summarize(values, EVENT_2024, comparison_dates(rain, EVENT_2024, cutoff, prior),
                                           reference=control)})
    return pd.DataFrame(output)


if __name__ == "__main__":
    rain_2024 = pd.concat([rain_at(ROOT / f"rain_{name}.json") for name in ("dobong", "dongducheon")],
                          axis=1).max(axis=1, skipna=False)
    weather = {EVENT_2022: rain_at(FIRST / "weather.json"), EVENT_2024: rain_2024}
    daily = load_daily()
    results = run_daily(daily, weather)
    results.to_csv(ROOT / "daily_replication.csv", index=False, encoding="utf-8-sig")
    print(results.loc[results.model.eq("main")].drop(columns="baseline_dates").to_string(index=False))
    hourly = run_hourly(daily, rain_2024)
    hourly.to_csv(ROOT / "hourly_replication.csv", index=False, encoding="utf-8-sig")
    print(hourly.loc[~hourly.window.str.startswith("hour_") & hourly.station.eq("도봉산")]
          .drop(columns="baseline_dates").to_string(index=False))
