# Traffic Volume Model Evaluation

## Chronological data splits

- **Train:** 28,403 rows, 2012-10-02 09:00:00 through 2017-05-10 05:00:00
- **Validation:** 6,086 rows, 2017-05-10 06:00:00 through 2018-01-19 15:00:00
- **Test:** 6,086 rows, 2018-01-19 16:00:00 through 2018-09-30 23:00:00

Rows sharing a timestamp remain in the same partition. The chronological test set is held out from model and preprocessing fitting.

## Baselines, models, and selection

- **Baseline: average for hour and weekday:** Predicts the average training volume for the same hour and day of week.
- **Baseline: same hour last week:** Repeats the volume observed exactly seven days earlier. When that hour is missing, it uses the hour-and-weekday average.
- **Baseline: previous hour:** Repeats the volume observed one hour earlier. When that hour is missing, it uses the hour-and-weekday average.
- **LinearRegression:** Fits a weighted straight-line relationship between the assembled features and traffic volume. It is simple and interpretable.
- **RandomForestRegressor:** Averages many decision trees trained on different feature/data samples. It can model non-linear patterns while reducing the instability of a single tree.
- **GBTRegressor:** Builds decision trees sequentially, with each new tree focusing on errors from earlier trees. It can model complex patterns but may take longer to train.

**Selected model: RandomForestRegressor.** It had the lowest validation RMSE of the trained models (303.46 vehicles/hour); validation MAE 207.84 was used as the tie-breaker.

The model is selected on validation RMSE rather than test performance so the test set remains an unbiased final evaluation. Lower MAE and RMSE mean smaller prediction errors; higher R² means more observed variation is explained by the model.

## Results comparison

| Model | Validation MAE | Validation RMSE | Validation R² | Test MAE | Test RMSE | Test R² | Selected |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Baseline: average for hour and weekday | 285.00 | 501.40 | 0.9350 | 260.85 | 448.11 | 0.9488 | No |
| Baseline: same hour last week | 331.02 | 636.67 | 0.8951 | 321.68 | 624.41 | 0.9005 | No |
| Baseline: previous hour | 587.48 | 823.66 | 0.8245 | 588.77 | 813.79 | 0.8310 | No |
| LinearRegression | 351.55 | 489.27 | 0.9381 | 345.17 | 478.25 | 0.9416 | No |
| RandomForestRegressor | 207.84 | 303.46 | 0.9762 | 201.66 | 293.66 | 0.9780 | Yes |
| GBTRegressor | 214.25 | 313.54 | 0.9746 | 205.18 | 299.33 | 0.9771 | No |

On the untouched chronological test set, RandomForestRegressor achieved MAE 201.66, RMSE 293.66, and R² 0.9780.

The hour-and-weekday average has a test MAE of 260.85. The selected model's error is 22.7% lower. Models and baselines are scored on identical rows.

The model uses traffic observed one hour earlier, so this result applies to one-hour-ahead prediction only.

## What the selected model relies on

| Input | Importance |
|---|---:|
| traffic_volume_lag_1h | 49.4% |
| traffic_volume_lag_24h | 30.8% |
| hour | 15.4% |
| weekend | 2.8% |
| day_of_week | 1.0% |
| holiday | 0.2% |
| temp | 0.1% |
| month | 0.1% |
| weather_main | 0.0% |
| clouds_all | 0.0% |
| rain_1h | 0.0% |
| snow_1h | 0.0% |

Importance is the share of error reduction inside the trees. It does not prove that an input causes traffic.

## Evaluation visualizations

![Model metric comparison](../figures/model_metrics_comparison.png)

Validation and test metrics are displayed side by side for each model.

![Actual versus predicted](../figures/test_actual_vs_predicted.png)

Actual versus predicted values for a deterministic random sample of 2,000 selected-model test rows. Points nearer the diagonal indicate more accurate predictions.

![Weekly test predictions](../figures/test_weekly_actual_vs_predicted.png)

Spark-aggregated weekly actual and predicted averages on the test period show whether the model follows the broad temporal pattern.

## Leakage controls

- `traffic_volume` is the label only and is never included in the feature vector.
- The split is chronological; no random split is used.
- Numeric median imputers, categorical StringIndexers, OneHotEncoders, and regressors are fitted on training rows only inside each Spark ML Pipeline.
- Validation is used for model selection. Test rows are evaluated only after the winner is selected.
- `date_time` is used for ordering and evaluation charts, not assembled as a prediction feature.

Detailed metrics are available in the JSON file and CSV results table.
