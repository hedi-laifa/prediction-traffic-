# Phase 5: Congestion levels

Run Phases 2 and 4 first, because this step uses the saved regression model:

```powershell
python scripts\train_models.py
python scripts\train_congestion_classifier.py
```

The split fractions of both steps must match; the script stops if they differ,
so the regression model can never have trained on congestion test rows.

## Method used

1. The regression model predicts the traffic volume.
2. Two thresholds turn that volume into **Low**, **Moderate**, or **High**.

Streaming, the dashboard, and `scripts/predict_congestion.py` all use this
method through `src/models/congestion_detection.py`.

## Thresholds

The thresholds are the one-third and two-thirds quantiles of the training
volumes: Low up to 2,208 and Moderate up to 4,567 vehicles/hour. They are
computed on training rows only, saved in
`reports/results/congestion_classifier_metadata.json`, and never recalculated.

These are relative levels for this road. The dataset has no speed or road
capacity, so it cannot show real traffic jams: in a jam, few cars pass and the
volume can look low.

## Methods compared

Test period: 2018-01-19 to 2018-09-30, 6,086 hours, identical rows.

| Method | Uses recent traffic | Accuracy | Macro F1 | Recall for High |
|---|:---:|---:|---:|---:|
| Usual level for hour and weekday (rule) | No | 90.1% | 0.901 | 91.1% |
| Random Forest: calendar and weather | No | 84.9% | 0.850 | 91.0% |
| Random Forest: with recent traffic | Yes | 91.8% | 0.918 | 94.1% |
| **Predicted volume with thresholds** | Yes | **91.9%** | **0.919** | **95.0%** |

- The classifier using only calendar and weather loses to the simple rule.
- Most of the improvement comes from knowing the traffic one and 24 hours
  earlier. With that information, the two approaches are almost equal.
- The volume method was kept because it has the best macro F1 on validation. It
  also needs one model instead of two, and its volume and level always agree.

Macro F1 is the plain average of the three class F1 scores. Recall for High is
the share of truly High hours that were detected.

## Leakage controls

`traffic_volume` of the predicted hour creates the label and is never an input.
Recent traffic means volumes observed exactly one and 24 hours earlier, so the
results apply to one-hour-ahead prediction. Thresholds, encoders, imputers,
rules, and models are learned from training rows only.

## Outputs

- `reports/summaries/congestion_classification_report.md`
- `reports/results/congestion_classification_metrics.json` and `.csv`
- `reports/results/congestion_classifier_metadata.json`: the thresholds

The two classifiers are trained again for each comparison and are not saved, because
the project does not use them.

Apply the method to new Parquet observations:

```powershell
python scripts\predict_congestion.py
```

Use `--input`, `--output`, and `--model` to override paths, and `--history` to
supply observed traffic when the input has no labels.
