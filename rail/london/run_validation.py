"""Daily station-entry replication for the Turnpike Lane flood closures."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
EVENT = pd.Timestamp("2021-07-25")
OTHER_FLOOD = pd.Timestamp("2021-07-12")
STEP4 = pd.Timestamp("2021-07-19")
EXCLUDED = pd.to_datetime(["2021-07-11", "2021-07-12", "2021-07-25", "2021-08-29", "2021-08-30"])
STATIONS = {
    "closed_station": ["Turnpike Lane"],
    "north_alternative": ["Wood Green"],
    "south_alternative": ["Manor House"],
    "alternatives_total": ["Wood Green", "Manor House"],
    "three_station_corridor": ["Wood Green", "Turnpike Lane", "Manor House"],
    "north_second_station": ["Bounds Green"],
    "four_station_corridor": ["Bounds Green", "Wood Green", "Turnpike Lane", "Manor House"],
}
OUTER_NORTH = ["Bounds Green", "Arnos Grove", "Southgate", "Oakwood", "Cockfosters"]


def load_data():
    ridership = pd.read_csv(ROOT / "tfl_2021.csv", dtype={"TravelDate": str})
    ridership["TravelDate"] = pd.to_datetime(ridership.TravelDate, format="%Y%m%d")
    assert not ridership.duplicated(["TravelDate", "Station"]).any()
    archive = json.loads((ROOT / "weather.json").read_text(encoding="utf-8"))["daily"]
    rain = pd.Series(archive["precipitation_sum"], index=pd.to_datetime(archive["time"]))
    entries = ridership.pivot(index="TravelDate", columns="Station", values="EntryTapCount").loc[rain.index]
    exits = ridership.pivot(index="TravelDate", columns="Station", values="ExitTapCount").loc[rain.index]
    return entries, exits, rain


def compare(values, event, dates, adjust=None, use_median=False):
    assert len(dates) >= 4
    assert values.loc[dates].notna().all() and values.loc[event] >= 0

    def predict(day, training):
        target = values.loc[training]
        scalar = 1
        if adjust is not None:
            target = target / adjust.loc[training]
            scalar = adjust.loc[day]
        return scalar * (target.median() if use_median else target.mean())

    baseline = predict(event, dates)
    residuals = pd.Series({d: values.loc[d] - predict(d, dates.difference([d])) for d in dates})
    observed = values.loc[event]
    delta = observed - baseline
    return {
        "actual": int(observed), "baseline": round(baseline, 3), "delta": round(delta, 3),
        "pct": round(100 * delta / baseline, 3), "n": len(dates),
        "placebo_min": round(residuals.min(), 3), "placebo_max": round(residuals.max(), 3),
        "placebo_rank_abs": 1 + int(residuals.abs().ge(abs(delta)).sum()),
        "control_dates": " ".join(dates.strftime("%Y-%m-%d")),
    }


def run():
    entries, exits, rain = load_data()
    rows = []
    event_dates = {
        "primary_flood": EVENT,
        "following_day": EVENT + pd.Timedelta(days=1),
        "other_flood": OTHER_FLOOD,
    }
    for period, date in event_dates.items():
        candidates = rain.index[(rain.index.dayofweek == date.dayofweek) & (rain <= 10)].difference(EXCLUDED)
        eligible = candidates[candidates != date]
        assert date not in eligible
        for direction, matrix in (("entry", entries), ("exit", exits)):
            matched = eligible.append(pd.DatetimeIndex([date]))
            assert matrix.loc[matched, sorted(set(OUTER_NORTH).union(*STATIONS.values()))].notna().all().all()
            other = matrix.drop(columns=STATIONS["four_station_corridor"])
            # Use stable gates only, so a change in reporting coverage does not drive the network benchmark.
            supported = other.loc[matched].notna().all()
            network = other.loc[:, supported].sum(axis=1)
            for name, stations in STATIONS.items():
                values = matrix.loc[:, stations].sum(axis=1, min_count=len(stations))
                reference_local = matrix.loc[:, sorted(set(OUTER_NORTH).difference(stations))].sum(axis=1)
                specs = [
                    ("main", eligible, None, False),
                    ("drier", eligible[rain.loc[eligible] <= 2], None, False),
                    ("within_six_weeks", eligible[abs(eligible - date) <= pd.Timedelta(weeks=6)], None, False),
                    ("median", eligible, None, True),
                    ("network_adjusted", eligible, network, False),
                    ("outer_piccadilly_adjusted", eligible, reference_local, False),
                ]
                if period != "other_flood":
                    specs.extend([
                        ("step4_only", eligible[eligible >= STEP4], None, False),
                        ("step4_network_adjusted", eligible[eligible >= STEP4], network, False),
                    ])
                else:
                    specs.append(("pre_step4", eligible[eligible < STEP4], None, False))
                for label, dates, adjust, median in specs:
                    rows.append({"period": period, "date": date.date(), "direction": direction,
                                 "scope": name, "specification": label,
                                 **compare(values, date, dates, adjust, use_median=median)})
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "london_replication_results.csv", index=False, encoding="utf-8-sig")
    matched = result.loc[
        result.scope.isin(["alternatives_total", "three_station_corridor"])
        & result.direction.eq("entry") & result.specification.eq("main")
    ].pivot(index=["period", "date"], columns="scope", values=["actual", "baseline"])
    shares = pd.DataFrame(index=matched.index)
    for key in ("actual", "baseline"):
        shares[key + "_share_pct"] = 100 * (
            matched[(key, "alternatives_total")] / matched[(key, "three_station_corridor")]
        )
    shares["change_pp"] = shares["actual_share_pct"] - shares["baseline_share_pct"]
    shares.round(3).to_csv(ROOT / "corridor_entry_shares.csv", encoding="utf-8-sig")
    print(result.loc[(result.direction == "entry") & (result.specification == "main")]
          .drop(columns="control_dates").to_string(index=False))
    print(result.loc[(result.period == "primary_flood") & (result.direction == "entry")
                     & (result.scope.isin(["alternatives_total", "three_station_corridor"]))]
          .drop(columns="control_dates").to_string(index=False))


if __name__ == "__main__":
    run()
