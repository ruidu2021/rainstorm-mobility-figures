"""Compare documented corridor-days with dry same-weekday reference windows."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from inputs import DATES


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("candidates", type=Path, help="Curated operating-event days with event_id, candidate_id, origin, destination and date")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    edge_keys = pd.read_csv(args.inputs/"edges.csv").set_index(["origin_code","destination_code"]).index
    if not edge_keys.is_unique:
        raise ValueError("This analysis requires one column per directed edge")
    edge_position = pd.Series(np.arange(len(edge_keys)),index=edge_keys)
    dates = pd.Series(np.arange(len(DATES)), index=DATES)
    calendar = pd.read_csv(args.inputs/"calendar.csv",parse_dates=["date"]).set_index("date").reindex(DATES)
    regular = ~calendar[["is_holiday_rest_day","is_makeup_workday"]].eq(1).any(axis=1)
    w = pd.read_csv(args.inputs/"rainfall.csv",parse_dates=["date"])
    low = w.assign(low=(w.rain_sum_mm<25)&(w.max_1h_rain_mm<12)).pivot(index="date",columns="city_id",values="low")
    events = pd.read_csv(args.candidates,parse_dates=["date"])
    events = events[events.date.map(regular).fillna(False)]
    with np.load(args.inputs/"flows.npz",allow_pickle=False) as a:
        flow = a["canonical_flow"]
        flow = np.where(a["paired_mask"] & np.isfinite(flow) & (flow>=0),flow,np.nan)
    details = []
    for row in events.itertuples(index=False):
        j = edge_position.loc[(row.origin,row.destination)]
        actual = flow[dates.loc[row.date],j]
        for weeks in (6,8,12):
            history = row.date - pd.to_timedelta(7*np.arange(1,weeks+1),unit="d")
            history = history[history.isin(DATES)]
            keep = regular.loc[history].to_numpy() & low.loc[history,row.origin].to_numpy() & low.loc[history,row.destination].to_numpy()
            h = flow[dates.loc[history[keep]],j]
            n = np.isfinite(h).sum()
            base = np.nanmean(h) if n>=4 else np.nan
            difference = 100*(actual/base-1) if base>0 else np.nan
            details.append((row.event_id,row.candidate_id,row.origin,row.destination,row.date,
                            bool(low.loc[row.date,row.destination]),weeks,n,base,difference))
    cases = pd.DataFrame(details,columns=["event_id","candidate_id","origin","destination","date","low_destination",
                                         "baseline_weeks","n_history","baseline","pct_change"])
    results = []
    for event,g in cases.groupby("event_id"):
        for support,data in (("all",g),("low_destination",g[g.low_destination])):
            if data.empty:
                continue
            balanced = data.pivot(index=["candidate_id","origin","destination","date"],columns="baseline_weeks",values="pct_change").dropna()
            for weeks in (6,8,12):
                values = balanced[weeks]
                results.append((event,support,weeks,len(values),(values>0).sum(),values.median()))
    summary = pd.DataFrame(results,columns=["event_id","sample","baseline_weeks","matched_n","above_baseline_n","median_pct"])
    cases.to_csv(args.output/"corridor_baseline_detail.csv",index=False)
    summary.to_csv(args.output/"corridor_baseline_sensitivity.csv",index=False)


if __name__ == "__main__":
    main()
