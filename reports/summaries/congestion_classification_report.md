# Traffic Congestion Report

## Thresholds and traffic-volume distribution

Thresholds were computed from 28,403 chronological training rows only. The approximate 33rd percentile is 2208.0 vehicles/hour; the approximate 67th percentile is 4567.0 vehicles/hour.

The training distribution ranged from 0 to 7,280 vehicles/hour, with mean 3264.6 and approximate median 3358.0.

- **Low:** traffic volume <= 2208.0
- **Moderate:** traffic volume > 2208.0 and <= 4567.0
- **High:** traffic volume > 4567.0

These cutoffs are data-driven training terciles rather than arbitrary fixed numbers. They aim to give reasonably represented classes while avoiding any information from validation/test labels. They express relative congestion within this dataset, not measured road capacity; operational deployment should recalibrate them with traffic engineering standards.

![Training traffic volume distribution](../figures/training_traffic_volume_distribution.png)

The histogram is aggregated by Spark from training rows only. Dashed lines show the approximate quantile boundaries used for the labels.

## Chronological splits and class balance

- **Train:** 28,403 rows, 2012-10-02 09:00:00 through 2017-05-10 05:00:00; class counts {'Low': 9455, 'Moderate': 9454, 'High': 9494}
- **Validation:** 6,086 rows, 2017-05-10 06:00:00 through 2018-01-19 15:00:00; class counts {'Low': 1894, 'Moderate': 2036, 'High': 2156}
- **Test:** 6,086 rows, 2018-01-19 16:00:00 through 2018-09-30 23:00:00; class counts {'Low': 1952, 'Moderate': 1975, 'High': 2159}

Thresholds are derived on training rows and then kept fixed for all partitions. Numeric imputers, StringIndexers, OneHotEncoders, and all models are fitted on training rows only. VectorAssembler combines the prepared features without learning from validation or test rows.

## Method comparison

**The project uses: Predicted volume with thresholds.** The regression model predicts the volume, then the thresholds above give the level. The best macro F1 on validation belongs to: Predicted volume with thresholds.

| Method | Uses recent traffic | Validation macro F1 | Test accuracy | Test macro F1 | Test recall for High |
|---|:---:|---:|---:|---:|---:|
| Baseline: usual level for hour and weekday | No | 0.8941 | 0.9006 | 0.9006 | 0.9106 |
| Random Forest: calendar and weather | No | 0.8529 | 0.8492 | 0.8505 | 0.9097 |
| Random Forest: with recent traffic | Yes | 0.9183 | 0.9175 | 0.9175 | 0.9407 |
| Predicted volume with thresholds | Yes | 0.9235 | 0.9192 | 0.9191 | 0.9500 |

All methods are scored on identical rows. Compare methods that use the same information: recent traffic means the volumes observed one and 24 hours earlier, which are only known for one-hour-ahead prediction. The classifiers with and without it show how much that information adds.

![Method comparison](../figures/congestion_classification_metrics.png)

## Detailed results of the method used

- **Accuracy:** 0.9192
- **Weighted precision:** 0.9200
- **Weighted recall:** 0.9192
- **Weighted F1-score:** 0.9192

The confusion matrix rows are actual classes and columns are predicted classes. Off-diagonal counts show which congestion levels are confused.

| Actual \ Predicted | Low | Moderate | High |
|---|---:|---:|---:|
| Low | 1,825 | 126 | 1 |
| Moderate | 47 | 1,718 | 210 |
| High | 0 | 108 | 2,051 |

![Test confusion matrix](../figures/congestion_confusion_matrix.png)

The heatmap makes correct classifications (the diagonal) and the types of errors visible by class.

## Limits

- The levels are ranges of volume. The dataset has no speed or road capacity, so a real jam, where few cars pass, can look like low traffic.
- Tercile thresholds make about one third of training hours High. This is relative to this road, not an official standard.
- `traffic_volume` for the hour being predicted is never an input, because the level is computed from it.
