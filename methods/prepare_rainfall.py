"""Convert prefecture-level monthly cumulative precipitation tables to local days."""
from argparse import ArgumentParser
from pathlib import Path
import re

import numpy as np
import pandas as pd


def read_workbook(path):
    frame = pd.read_excel(path, sheet_name=0)
    frame.columns = frame.columns.map(str)
    hours = sorted(c for c in frame if re.fullmatch(r"\d{10}", c))
    if not hours:
        raise ValueError(f"No UTC hour fields found in {path.name}")
    ids = pd.to_numeric(frame["CityC"], errors="raise").astype(int).rename("city_id")
    frame = frame.set_index(ids).sort_index()
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate city codes in {path.name}")
    values = frame[hours].apply(pd.to_numeric, errors="coerce").to_numpy()
    return frame.index, pd.to_datetime(hours, format="%Y%m%d%H"), values


def daily_totals(files):
    current = None
    for ix, path in enumerate(files):
        ids, hours, values = current if current is not None else read_workbook(path)
        current = read_workbook(files[ix+1]) if ix+1 < len(files) else None
        for day in hours.normalize().unique():
            cols = np.flatnonzero(hours.normalize() == day)
            expected = pd.date_range(day, periods=24, freq="h")
            if not hours[cols].equals(expected):
                continue
            block = values[:, cols]
            increments = np.full_like(block,np.nan,dtype=float)
            increments[:,0] = block[:,1]
            increments[:,1:23] = block[:,2:] - block[:,1:23]
            target = day + pd.Timedelta(days=1)
            if cols[-1]+1 < len(hours) and hours[cols[-1]+1] == target:
                increments[:,23] = values[:,cols[-1]+1] - block[:,23]
            elif current is not None and current[1][0] == target:
                first = pd.Series(current[2][:,0], index=current[0]).reindex(ids)
                increments[:,23] = first.to_numpy() - block[:,23]
            increments[(increments < 0) & (increments >= -1e-8)] = 0
            increments[increments < -1e-8] = np.nan
            dates = pd.date_range(day+pd.Timedelta(hours=9), periods=24, freq="h").normalize()
            for local_day in dates.unique():
                a = increments[:,dates == local_day]
                valid = np.isfinite(a)
                yield pd.DataFrame({"city_id":ids, "date":local_day, "rain_sum_mm":np.nansum(a,axis=1)*1000,
                                    "max_1h_rain_mm":np.where(valid,a,-np.inf).max(axis=1)*1000})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("monthly_files",type=Path,help="Directory of dated prefecture workbooks")
    parser.add_argument("output",type=Path)
    parser.add_argument("--start",default="2023-01-01")
    parser.add_argument("--end",default="2025-12-31")
    args = parser.parse_args()
    months = pd.period_range(pd.Timestamp(args.start)-pd.Timedelta(hours=8), args.end, freq="M")
    found = {}
    for path in args.monthly_files.glob("*.xlsx"):
        last = re.search(r"(?<!\d)(\d{6})(?!\d)",path.stem)
        if last and last.group(1) in {m.strftime("%Y%m") for m in months}:
            if last.group(1) in found:
                raise ValueError(f"More than one workbook for {last.group(1)}")
            found[last.group(1)] = path
    files = [found[m.strftime("%Y%m")] for m in months]
    data = pd.concat(daily_totals(files),ignore_index=True)
    data = data[data.date.between(args.start,args.end)]
    data["max_1h_rain_mm"] = data.max_1h_rain_mm.replace(-np.inf,np.nan)
    summary = data.groupby(["city_id","date"], as_index=False).agg(
        rain_sum_mm=("rain_sum_mm","sum"), max_1h_rain_mm=("max_1h_rain_mm","max"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    summary.to_csv(args.output,index=False,float_format="%.12g")


if __name__=="__main__":
    main()
