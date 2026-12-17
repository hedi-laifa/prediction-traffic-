# Streamlit dashboard

The dashboard is a presentation layer over the existing PySpark data and
MLlib modules. Aggregations and single-row predictions use Spark; evaluation
metrics are read from the JSON artifacts produced by model training. The
dashboard loads saved `PipelineModel`s and does not train or retrain models.

## Start it

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_dashboard.ps1
```

Open http://127.0.0.1:8501 and stop it with Ctrl+C. The cleaned data, the model, and
the results are included. If one is missing, the page shows the command that creates
it; `python scripts\run_all.py` creates them all.

## Pages and data sources

- **Overview:** an average week as a heatmap, the main test results, and how the
  project works.
- **Traffic patterns:** hourly, weekly, monthly, and weather patterns, with filters
  for years and day type. Spark aggregates once; the filters use those small tables.
- **Prediction:** choose a date and hour. The page fills in the recorded weather, or
  you can set your own. It shows the predicted volume and level next to the observed
  and usual volumes, then the whole day. It says whether the date was used for
  training.
- **Congestion levels:** thresholds, when each level happens, the four methods
  compared, and the confusion matrix.
- **Live stream:** follows a running stream and refreshes every five seconds. The
  recorded run (`reports/streaming/`) covers the whole test period, so the page is
  useful even when no stream is running.
- **Model results:** models against simple rules, errors by condition, and what the
  model relies on.
- **Data and method:** problems corrected in the raw file, the chronological split,
  limits, and the data source.

## Design

Charts are interactive (Altair, installed with Streamlit): point at them for exact
values. Colors are set in `dashboard/theme.py`. Green, amber, and red always mean the
Low, Moderate, and High levels and always come with a label. The Overpass font is
stored in `dashboard/static/` under the SIL Open Font License, so no internet
connection is needed. Start the dashboard from the project root, so that
`.streamlit/config.toml` is used.

## Missing artifacts

If cleaned data is missing, the pages explain that preprocessing must be run.
Prediction pages show the expected model path and the corresponding training
command if a saved model is unavailable. The dashboard never substitutes
example predictions or hardcoded evaluation values.
