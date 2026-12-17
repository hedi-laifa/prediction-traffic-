# Phase 3: Exploratory Data Analysis

Run Phase 2 first so the cleaned Parquet dataset exists, then run from the
project root with the virtual environment active:

```powershell
python scripts\run_eda.py
```

By default this reads `data/processed/traffic_cleaned.parquet` and generates:

- Nine PNG charts in `reports/figures/`.
- A written findings report at `reports/summaries/eda_report.md`.
- Detailed aggregated results at `reports/results/eda_statistics.json`.

The input, figure directory, report, and statistics paths are in the `eda`
section of `config/config.yaml`. They can be overridden without editing config:

```powershell
python scripts\run_eda.py `
  --input "C:\data\traffic_cleaned.parquet" `
  --figures "C:\data\figures" `
  --report "C:\data\eda_report.md" `
  --statistics "C:\data\eda_statistics.json"
```

Spark uses the configured `America/Chicago` session timezone so the dataset's
local Minneapolis timestamps produce the expected hour, weekday, and weekly
time-series groupings.

## Missing periods

The report lists the longest gaps and the number of missing hours. The largest
gap runs from 2014-08-08 01:00 to 2015-06-11 20:00 (about 307 days). Weekly
charts break the line wherever a whole week has no data, instead of joining the
points on each side. No values are invented for these periods.

## What is analyzed

The pipeline uses Spark DataFrame aggregations for the traffic-volume
distribution, hourly/day/month averages, weekday/weekend comparison, weather
group averages (findings use groups with at least 100 hours), temperature bins, rainfall ranges, and weekly time series.
Only the resulting compact summary rows are collected for Matplotlib; the full
dataset is never converted to Pandas.

The temperature chart shows Spark-computed mean traffic for temperature bins
and reports Pearson correlation on valid pairs. Rainfall is grouped into five
ranges (`0`, `(0, 0.1]`, `(0.1, 1]`, `(1, 5]`, and `>5` mm). The time series
plots weekly average traffic, reducing hourly noise while preserving the
long-term pattern. The report states group sample counts where useful and
cautions that association is not causation.

Rush hours are identified from the three highest average traffic hours in the
dataset; this is descriptive, not a forecast. All derived findings are
generated from the data at run time, so no result values are assumed when the
cleaned dataset is unavailable.
