# Analysis and case workflows

These scripts accompany the figure code in this repository. They document the study calculations and use external inputs supplied by the reader.

The national workflow uses the [Gaode Migration platform](https://report.amap.com/migrate/page.do) for the directed mobility indices. The prefecture-level precipitation workbooks used for the study are based on [Copernicus ERA5-Land hourly total precipitation](https://doi.org/10.24381/cds.e2161bac). Obtain the inputs through authorised access. The synthetic example below is a generated network with simulated values.

## Run the synthetic example

Install Python 3.11 or newer and its dependencies in a virtual environment.

    python -m pip install -r requirements.txt
    python run_demo.py ./demo

The example creates a fictional city network, simulated rain and mobility indices, and uses the same national scripts as the study. It exercises event clustering, the fixed-mix comparison, the exposure decomposition and the primary geography-matched specification. For the synchronous-coverage regressions, install R with the CRAN packages data.table and fixest, then pass Rscript to the example.

    Rscript -e 'install.packages(c("data.table", "fixest"), repos="https://cloud.r-project.org")'
    python run_demo.py ./demo_with_r --rscript Rscript

Each example writes synthetic input files and results to the chosen directory. These results are for checking execution. The manuscript estimates require the archived inputs.

## Study inputs

The national scripts take a local input directory. The released files contain the schema below. The input values come from the providers or the corresponding author's permitted archive access.

| File | Required fields or layout |
| --- | --- |
| cities.csv | One numeric city_id per row. process_lon and process_lat are the event-footprint centroids. comparison_lon and comparison_lat are the geographic comparison coordinates. All coordinates are in WGS84 decimal degrees. |
| rainfall.csv | One city_id, date, rain_sum_mm and max_1h_rain_mm per city-day. The date is local China Standard Time. |
| calendar.csv | One date, is_holiday_rest_day and is_makeup_workday row per day. The last two fields are binary indicators. |
| edges.csv | One origin_code and destination_code row per directed edge in the study's pre-screened, population-mapped edge roster. Use the same edge order for the arrays. |
| flows.npz | canonical_flow and Boolean paired_mask with one row per date from 2023-01-01 through 2025-12-31, and one column per row in edges.csv. |

Use the ZIP-based NumPy array format with numeric arrays and pickle loading disabled. The scripts apply the 99% training-period availability filter after the pre-screened roster has been provided. The release's optional OD adapter takes already keyed arrays named outbound and inbound in the same order and applies the paired arithmetic-mean rule.

The footprint centroids were computed from administrative geographic polygons in EPSG:6933 and converted back to EPSG:4326. The footprint join used administrative division codes. The geographic comparison archives used prefecture codes and the project's point coordinates for records without a matched polygon. Supply these two coordinate sets separately to reproduce the original geometry. The repository contains no boundary layers.

The optional rainfall adapter reads monthly prefecture Excel tables in the input folder. It uses CityC and UTC YYYYMMDDHH columns, recovers the increments from within-day UTC accumulations and aggregates interval ends to local days. The full study rebuild starts with the December 2022 workbook and uses the files through December 2025.

    python methods/prepare_rainfall.py authorized_monthly_tables authorized_inputs/rainfall.csv
    python methods/prepare_od.py authorized_sources.npz authorized_inputs/flows.npz

## Run the national analysis

Run these commands from the repository root. Substitute a path to your approved inputs and choose a working directory outside the repository before running on real data.

    python methods/build_processes.py authorized_inputs work
    python methods/exposure.py authorized_inputs work
    python methods/destination_summary.py work
    Rscript methods/process_models.R work
    python methods/geographic_panel.py authorized_inputs work
    python methods/geographic_estimates.py work

The main result tables are figure_1a_joint_rates.csv, destination_counterfactual.csv, process_means.csv, process_gradients.csv and estimates.csv. The plotting scripts use the archived figure-ready tables listed in the README, some of which are curated extracts of these analysis outputs. The numeric source tables, geographic layers and case graphics are external inputs. The geography analysis includes the alternative coverage and distance specifications and matched lead comparisons. Working tables contain origin, event and link information and should stay with the authorized inputs.

## Supporting rail cases

- New York. Run rail/nyc/fetch_nyc.py and then rail/nyc/analyse_nyc.py. The downloader uses the New York state open-data endpoints, the Transit Data Lab stop-event archive and NOAA's GHCN-Daily station data. The two scripts write working files under rail/nyc.
- London. Run rail/london/run_validation.py after placing the 2021 TfL station footfall extract in that folder as tfl_2021.csv and the [Open-Meteo daily query](https://archive-api.open-meteo.com/v1/archive?latitude=51.59&longitude=-0.107&start_date=2021-06-01&end_date=2021-09-30&daily=precipitation_sum&timezone=Europe%2FLondon) as weather.json.
- Seoul. The line 9 script requires the Seoul Metro hourly archive seoul_hourly_lines_1_8_2022.csv, the daily snapshot seoul_daily_OA12914_snapshot.parquet and the matched Open-Meteo daily weather.json. The line 1 sensitivity script uses the same daily snapshot plus hourly_2024.csv and the rain_dobong.json and rain_dongducheon.json baselines. The Seoul sources are [OA-12921](https://data.seoul.go.kr/dataList/OA-12921/S/1/datasetView.do), [OA-12914](https://data.seoul.go.kr/dataList/OA-12914/S/1/datasetView.do) and the [archived ridership snapshot](https://github.com/studio-js/seoul-subway-ridership).

## Documented intercity disruptions

Run python methods/corridor_checks.py with the authorized input directory, a curated candidate CSV and an output directory. The candidate file has event_id, candidate_id, origin, destination and date columns and contains the actual event days selected from operating notices. The script compares the same directed index with 6-, 8- and 12-week dry, ordinary-day reference windows and reports results on the common directional-day support. Supply the paired edge roster with every candidate edge for this calculation. The estimator describes all-mode mobility from Gaode. Reports of a detour or a rail cancellation establish service status for the relevant case.
