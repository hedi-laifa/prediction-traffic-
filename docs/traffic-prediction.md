# Phase 4: Traffic volume prediction

Run Phase 2 first so `data/processed/traffic_cleaned.parquet` exists. From the
project root with the documented Python/JDK environment active, train the
models:

```powershell
python scripts\train_models.py
```

By default the script saves the selected Spark ML `PipelineModel` in
`models/traffic_regression/`, a comparison table in
`reports/results/model_results.csv`, detailed metrics in
`reports/results/model_metrics.json`, a written comparison in
`reports/summaries/model_evaluation.md`, and three evaluation charts in
`reports/figures/`. Paths and chronological split fractions are configured in
`config/config.yaml`.

## Features and leakage controls

The target is `traffic_volume`. The feature vector uses:

- Calendar categories: hour, day of week, month, weekend.
- Weather measurements: temperature, rain, snow, and cloud coverage.
- Weather and holiday categories: `weather_main` and `holiday`.
- Historical target values: traffic observed exactly one hour and 24 hours
  before the row (`traffic_volume_lag_1h`, `traffic_volume_lag_24h`).

Lag values are joined by timestamp to earlier observations only. Values at the
same timestamp and future timestamps are never used as features. If the
specified prior-hour observation is absent, its lag is null and the Spark
`Imputer` handles it. Each row looks back 1 hour and 24 hours; the 24-hour lag
means the same local time on the previous day. The join never changes the row
count, including on the days when clocks change.
`date_time` is used for chronological splitting and evaluation charts, not
included in the feature vector. The current row's `traffic_volume` is the label
only; it is not assembled as an input feature.

The default split is chronological: 70% training, 15% validation, and 15% test.
Rows with identical timestamps remain together. Median imputers,
`StringIndexer`, `OneHotEncoder`, `VectorAssembler`, and each model are fit
inside one Spark ML Pipeline using training rows only. Unseen validation/test
categories are handled by the indexer/encoder invalid-category settings.

Historical lags make this a **rolling one-step-ahead** setup: at time *t*, the
observed traffic from earlier timestamps is available. If the intended use is a
multi-hour forecast without receiving new traffic observations, future lag
values must instead be generated recursively from predictions; do not pass
realized future traffic as history.

## Baselines

Three simple rules are scored on the same rows as the models: the training
average for the same hour and weekday, the same hour last week, and the previous
hour. When an earlier hour is missing, the last two use the hour-and-weekday
average. They live in `src/models/baselines.py`.

On the test period, the best rule (hour-and-weekday average) has an MAE of 260.9
vehicles/hour and the selected Random Forest 201.7, which is 22.7% lower. Linear
Regression does worse than that rule on the test set.

## Models and selection

1. **LinearRegression** is a regularized straight-line model.
2. **RandomForestRegressor** averages many decision trees to represent
   non-linear relationships more flexibly.
3. **GBTRegressor** builds trees sequentially, with later trees correcting
   earlier errors.

The winner is selected by the lowest validation RMSE; validation MAE breaks a
tie. This keeps the test set out of model selection. All three models' MAE,
RMSE, and R² are then reported on the chronological test set. MAE and RMSE are
errors in vehicles/hour (lower is better); RMSE penalizes larger errors more.
R² describes the share of target variation explained by the fitted model
(higher is generally better).

The report explains the chosen model using validation performance and states
its final test performance. It does not choose a winner based on test metrics,
which would bias the final evaluation.
Test lag features use only the observed prior-hour/prior-day targets available
before each test timestamp. This evaluates rolling one-step-ahead predictions;
it is not a multi-hour recursive forecast.

## Reusable prediction function

`models.prediction.predict_traffic` accepts a saved `PipelineModel` and
a Spark DataFrame. For already-observed, labeled rows, it can derive lags from
the input itself. For future unlabeled rows, pass a separate history DataFrame
containing `date_time` and observed `traffic_volume`:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

from models.prediction import load_saved_model, predict_traffic

model = load_saved_model(Path("models/traffic_regression"))
predictions = predict_traffic(
    model,
    future_features_df,
    historical_data=observed_history_df,
)
predictions.select("date_time", "prediction").show(10, truncate=False)
```

To save the predicted volume and congestion level of every row as Parquet, run:

```powershell
python scripts\predict_congestion.py
```
