from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
import time
import urllib.parse
import urllib.request
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "source_data"
DATA.mkdir(exist_ok=True)
EVENT = date(2023, 9, 29)
DAYS = [EVENT + timedelta(days=delta - 7*k) for k in range(9) for delta in (0, 1)]
# The archive partitions UTC timestamps; 20:00 to midnight EDT is in the next file.
OPS_DAYS = sorted({day + timedelta(days=shift) for day in DAYS for shift in (0, 1)})
SODA = "https://data.ny.gov/resource/"
OPS_ROOT = "https://data.transitlab.nyc/v1/subway_stop_events"


def get(url, path):
    if path.is_file() and path.stat().st_size:
        return path
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                payload = response.read()
            if not payload:
                raise ValueError("empty response")
            path.write_bytes(payload)
            return path
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(0.8*(attempt+1))
    raise AssertionError("retry loop should return or raise")


def entries(day):
    date_str = day.isoformat()
    name = f"nyc_subway_entries_{date_str}.csv"
    cols = "transit_timestamp,station_complex_id,station_complex,borough"
    query = {"$select": cols+",sum(ridership) as estimated_entries",
             "$where": f"transit_timestamp between '{day}T00:00:00' and '{day}T23:59:59' AND transit_mode = 'subway'",
             "$group": cols, "$limit": "25000", "$order": "transit_timestamp,station_complex_id"}
    f = get(SODA+"wujg-7c2s.csv?"+urllib.parse.urlencode(query), DATA/name)
    d = pd.read_csv(f)
    assert d.transit_timestamp.str.startswith(date_str).all()
    assert d.transit_timestamp.str.slice(11,13).nunique() == 24
    assert 350 < d.station_complex_id.nunique() <= 450
    assert not d.duplicated(["transit_timestamp","station_complex_id"]).any()
    return f"{date_str} entries {len(d)}"


def departures(day):
    name = f"nyc_subway_stop_events_{day}.parquet"
    path = DATA/name
    if path.exists():
        return f"{day} departures cached"
    url = f"{OPS_ROOT}/year={day.year}/month={day.month:02d}/{day}.parquet"
    incoming = path.with_suffix(".download.parquet")
    raw = get(url, incoming)
    frame = pd.read_parquet(raw, columns=["event","trip_uid","route_id","stop_id","departed_at"])
    frame = frame[frame.route_id.isin(["N","D","F","Q","R","B"]) & frame.event.eq("departed")]
    frame.to_parquet(path, index=False)
    incoming.unlink()
    return f"{day} departures {len(frame)}"


def other(relative_url, name):
    get(relative_url, DATA/name)
    return name


with ThreadPoolExecutor(max_workers=8) as threads:
    jobs = [threads.submit(entries,d) for d in DAYS] + [threads.submit(departures,d) for d in OPS_DAYS]
    jobs.append(threads.submit(other, SODA+"39hk-dx4f.csv?$limit=2000","mta_station_gtfs_crosswalk.csv"))
    for station in ("USW00094728","USW00094789"):
        jobs.append(threads.submit(other,"https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/"+station+".csv.gz",
                                   station+"_ghcn_daily.csv.gz"))
    for job in as_completed(jobs):
        print(job.result(), flush=True)
