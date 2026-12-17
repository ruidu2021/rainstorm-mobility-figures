from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, median
import csv
import json

ROOT = Path(__file__).resolve().parent
EVENT = "2022-08-09"
FOCUS = {
    "Dongjak L4": {("4", "431")},
    "Express Bus Terminal L3": {("3", "329")},
    "Express Bus Terminal L7": {("7", "2736")},
}
FOCUS["Express Bus Terminal L3+L7"] = (
    FOCUS["Express Bus Terminal L3"] | FOCUS["Express Bus Terminal L7"]
)
FOCUS["Two interchange stations"] = FOCUS["Dongjak L4"] | FOCUS["Express Bus Terminal L3+L7"]
EXCLUDED = FOCUS["Two interchange stations"]
WINDOWS = {
    "closure_06_14": (6, 14),
    "peak_07_10": (7, 10),
    "post_14_17": (14, 17),
    "dongjak_local_closure_06_18": (6, 18),
    "dongjak_post_18_21": (18, 21),
}


def write_csv(filename, records):
    with (ROOT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_hourly():
    observations = {}
    with (ROOT / "seoul_hourly_lines_1_8_2022.csv").open(encoding="cp949", newline="") as stream:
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


def run_hourly():
    weather = json.loads((ROOT / "weather.json").read_text())["daily"]
    rain = dict(zip(weather["time"], weather["precipitation_sum"]))
    tuesdays = [
        day for day, mm in rain.items()
        if day != EVENT and date.fromisoformat(day).weekday() == 1 and mm <= 10
    ]
    pre = [day for day in tuesdays if day < EVENT]
    dry = [day for day in tuesdays if rain[day] <= 2]
    weighted_windows = WINDOWS | {f"hour_{h:02}": (h, h + 1) for h in range(6, 21)}
    references, groups = defaultdict(set), defaultdict(set)
    observations = load_hourly()
    days = set(tuesdays + [EVENT])
    for day, line, station in observations:
        if day in days:
            references[day].add((line, station))
    common = set.intersection(*(references[day] for day in days))
    assert EXCLUDED <= common
    for line, station in common - EXCLUDED:
        groups[line].add((line, station))
    network = common - EXCLUDED
    results = []
    for label, keys in FOCUS.items():
        for window, (start, stop) in weighted_windows.items():
            def aggregate(selected):
                return {
                    day: sum(sum(observations[day, *key][start - 6:stop - 6]) for key in selected)
                    for day in days
                }

            y = aggregate(keys)
            x = aggregate(network)
            same = aggregate(set.union(*(groups[line] for line, _ in keys)))
            for spec, controls, adjust in (
                ("main", tuesdays, None), ("pre_event_only", pre, None),
                ("drier_days", dry, None), ("network_adjusted", tuesdays, x),
                ("same_line_adjusted", tuesdays, same),
            ):
                def prediction(day, training):
                    if adjust is None:
                        return mean(y[d] for d in training)
                    return adjust[day] * mean(y[d] / adjust[d] for d in training)

                expected = prediction(EVENT, controls)
                placebo = [y[d] - prediction(d, [k for k in controls if k != d]) for d in controls]
                diff = y[EVENT] - expected
                results.append(dict(group=label, window=window, specification=spec,
                                    observed=y[EVENT], expected=round(expected, 2),
                                    delta=round(diff, 2), pct=round(100 * diff / expected, 2),
                                    n_baseline=len(controls), placebo_min=round(min(placebo), 2),
                                    placebo_max=round(max(placebo), 2),
                                    placebo_rank_abs=1 + sum(abs(v) >= abs(diff) for v in placebo)))
    write_csv("hourly_model_results.csv", results)
    print("Matched Tuesdays", tuesdays, "balanced reference line-stations", len(network))
    for row in results:
        if row["window"] in WINDOWS and row["specification"] in ("main", "network_adjusted"):
            print(row)


def run_daily():
    import pandas as pd

    frame = pd.read_parquet(ROOT / "seoul_daily_OA12914_snapshot.parquet", filters=[
        ("date", ">=", pd.Timestamp("2022-06-01")), ("date", "<=", pd.Timestamp("2022-10-31"))
    ])
    frame["date"] = frame.date.dt.strftime("%Y-%m-%d")
    frame["line"] = frame.line.astype(str)
    frame["station"] = frame.station.astype(str).str.split("(", regex=False).str[0].str.strip()
    weather = json.loads((ROOT / "weather.json").read_text())["daily"]
    rain = dict(zip(weather["time"], weather["precipitation_sum"]))
    affected = {"노들", "흑석", "동작", "구반포", "신반포", "고속터미널", "사평"}
    line9 = frame[frame.line.isin(["9호선", "9호선2~3단계"])]
    print("Daily line-9 source labels", line9.line.unique(), "matched stations",
          sorted(affected & set(line9.station)))
    if affected - set(line9.station):
        raise ValueError("Unmatched interrupted stations")
    groups = {"Line 9 affected 7": line9[line9.station.isin(affected)], "Line 9 all": line9}
    results = []
    for label, subset in groups.items():
        daily = subset.groupby("date").agg(board=("board", "sum"), rows=("board", "size"))
        for event in ("2022-08-08", "2022-08-09"):
            weekdays = [day for day, mm in rain.items()
                        if day in daily.index and mm <= 10
                        and date.fromisoformat(day).weekday() == date.fromisoformat(event).weekday()
                        and day not in {"2022-06-06", "2022-08-15", "2022-09-12", "2022-10-03", "2022-10-10"}]
            for day in weekdays + [event]:
                if daily.loc[day, "rows"] != daily.loc[weekdays, "rows"].mode().iloc[0]:
                    print("Daily row count differs", label, day, daily.loc[day, "rows"])
            actual = int(daily.loc[event, "board"])
            expected = daily.loc[weekdays, "board"].mean()
            results.append(dict(group=label, date=event, observed=actual,
                                expected=round(expected, 2), delta=round(actual - expected, 2),
                                pct=round(100 * (actual - expected) / expected, 2),
                                n_baseline=len(weekdays)))
    write_csv("line9_daily_results.csv", results)
    print(*results, sep="\n")


if __name__ == "__main__":
    run_hourly()
    run_daily()
