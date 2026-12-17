"""Generate fictional inputs and run the national analysis in an isolated directory."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from methods.inputs import DATES, great_circle

HERE = Path(__file__).resolve().parent


def fictional_inputs(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(91)
    n = 40
    city = np.arange(1, n+1)
    # Fictional coordinates and integer IDs. All mobility and rain are generated.
    lon = np.repeat([20., 23.2, 26.4, 29.6, 32.8], 8) + rng.uniform(-.7,.7,n)
    lat = 48. + rng.uniform(-.75,.75,n)
    coords = pd.DataFrame(dict(city_id=city, process_lon=lon, process_lat=lat, comparison_lon=lon, comparison_lat=lat))
    coords.to_csv(folder/"cities.csv", index=False)
    d = great_circle(lon, lat)
    links = [(i, j) for i in range(n) for j in sorted(rng.choice([k for k in range(n) if k != i], 17, replace=False))]
    origins, destinations = np.array(links).T
    pd.DataFrame(dict(origin_code=city[origins], destination_code=city[destinations])).to_csv(folder/"edges.csv", index=False)
    rain = rng.uniform(0, 13, (len(DATES), n))
    peak = rain*rng.uniform(.15,.55,rain.shape)
    storm = np.zeros(rain.shape, dtype=bool)
    for day in range(63,len(DATES),8):
        centre = rng.integers(n)
        members = np.argsort(d[centre])[:rng.integers(3,8)]
        storm[day,members] = True
        rain[day,members] = rng.uniform(27,68,len(members))
        peak[day,members] = rng.uniform(7,24,len(members))
    pd.DataFrame(dict(date=np.repeat(DATES,n), city_id=np.tile(city,len(DATES)),
                      rain_sum_mm=rain.ravel(), max_1h_rain_mm=peak.ravel())).to_csv(folder/"rainfall.csv",index=False)
    baseline = rng.lognormal(3,.6,len(links))
    weekday = np.where(DATES.dayofweek >= 5, .88, 1.0)
    flows = (weekday[:,None]*baseline*rng.lognormal(0,.11,(len(DATES),len(links))) *
             (1 - .24*storm[:,origins])*(1 - .33*storm[:,destinations]))
    np.savez_compressed(folder/"flows.npz",canonical_flow=flows.astype(np.float32),
                        paired_mask=np.ones(flows.shape,dtype=bool))
    pd.DataFrame(dict(date=DATES,is_holiday_rest_day=0,is_makeup_workday=0)).to_csv(folder/"calendar.csv",index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("demo_dir",type=Path)
    parser.add_argument("--rscript", help="Optional command or path to Rscript with data.table and fixest")
    args = parser.parse_args()
    source = args.demo_dir.resolve()/"synthetic_inputs"
    output = args.demo_dir.resolve()/"outputs"
    if source.exists():
        raise SystemExit(f"Choose a fresh demo directory. {source} already exists.")
    fictional_inputs(source)
    for script in ("build_processes.py","exposure.py","geographic_panel.py"):
        subprocess.run([sys.executable, str(HERE/"methods"/script), str(source), str(output)],check=True)
    subprocess.run([sys.executable,str(HERE/"methods/destination_summary.py"),str(output)],check=True)
    subprocess.run([sys.executable,str(HERE/"methods/geographic_estimates.py"),str(output),"--primary-only"],check=True)
    if args.rscript:
        subprocess.run([args.rscript,str(HERE/"methods/process_models.R"),str(output)],check=True)
    required = {"city_day_process_main.csv", "city_day_process_strict.csv", "event_city_day_source.csv",
                "figure_1a_joint_rates.csv", "destination_counterfactual.csv", "estimates.csv"}
    assert required.issubset({p.name for p in output.glob('*.csv')})
    assert len(pd.read_csv(output/"figure_1a_joint_rates.csv"))==4
    assert len(pd.read_csv(output/"estimates.csv"))==4
    print(f"Synthetic workflow completed. Outputs: {output}")


if __name__ == "__main__":
    main()
