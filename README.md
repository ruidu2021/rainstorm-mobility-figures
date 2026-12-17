# Rainstorm mobility analysis and figures

Analysis and figure code accompanying *Mobility redistribution masks contraction during extreme rainfalls*.

The scripts plot Figs. 1–3 from completed analysis tables and generate and assemble the case graphics in Figs. 4–5. They do not fit the study models. The bootstrap dots in Fig. 1 reproduce the display with the original seeds and archived process data.

The analysis and case scripts are documented in [ANALYSIS.md](ANALYSIS.md). They are separate from the figure commands below. Merely running the figure commands does not fit the study models.

## Setup

Use Python 3.11 or later. Install the dependencies and make Arial available to Matplotlib.

    python -m pip install -r requirements.txt

## Figs. 1–3

    python src/plot_figures_1_2.py /path/to/tables /path/to/basemap /path/to/output
    python src/plot_figure_3.py /path/to/tables /path/to/basemap /path/to/prefecture_city_boundary.shp /path/to/output

Required inputs in the local tables directory:

| Figure | Input tables |
| --- | --- |
| Fig. 1 | figure_1_city_source.csv, figure_1_period_totals.csv, figure_1a_joint_rates.csv, figure_1a_process_rates.csv, figure_1b_fixed_mix.csv, figure_1b_decomposition.csv, event_city_day_source.csv |
| Fig. 2 | figure_1cd_coverage.csv, figure_c_source.csv, figure_d_source.csv |
| Fig. 3 | map_city_coordinates.csv, map_city_summary.csv, map_august_candidates.csv, figure_b_source.csv, figure_c_source.csv, figure_d_source.csv |

The basemap directory must contain the authorised province_2025.shp and ten_dash_line.shp layers with their shapefile sidecars. Fig. 3 also requires the project prefecture layer, whose city-code field is named 地级码.

## Figs. 4–5

    python src/assemble_figures_4_5.py /path/to/archived-panels /path/to/output --bold-font /path/to/Arial-Bold.ttf

Supply the original 600 dpi, 4251-pixel-wide exports under the names china.png, seoul_hourly.png, seoul_daily.png, london.png and new_york.png. To regenerate the individual case graphics from archived inputs, use:

    python src/plot_china_case.py /path/to/china-case /path/to/archived-panels
    python src/plot_seoul_london_cases.py /path/to/seoul-2022 /path/to/seoul-2024 /path/to/london /path/to/archived-panels
    python src/plot_new_york_case.py /path/to/new-york /path/to/archived-panels

| Input directory | Required local files |
| --- | --- |
| China case | transport_operations.sqlite, od_candidate_days.csv |
| Seoul 2022 | hourly_model_results.csv, seoul_hourly_lines_1_8_2022.csv, weather.json, seoul_daily_OA12914_snapshot.parquet |
| Seoul 2024 | daily_replication.csv, station_scope.csv, hourly_replication.csv, hourly_2024.csv |
| London | london_replication_results.csv, tfl_2021.csv, weather.json |
| New York | figure_brooklyn_streets.geojson, station_groups.csv, figure_hourly.csv, phase_estimates.csv |

The repository contains code and documentation, including a generator for entirely synthetic example inputs. Study tables, case exports, manuscript files, credentials and third-party basemaps are excluded.
