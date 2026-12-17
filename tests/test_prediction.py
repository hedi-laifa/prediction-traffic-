"""Regression prediction, leakage, and PipelineModel persistence tests."""

from datetime import timedelta

import pytest


def test_regression_model_round_trip_and_unlabeled_prediction(
    spark, project_data, persisted_models
) -> None:
    from data.feature_engineering import add_calendar_features
    from models.prediction import predict_traffic
    from pyspark.sql import functions as F

    original_model = persisted_models["regression"]
    loaded_model = persisted_models["loaded_regression"]
    test_inputs = persisted_models["regression_test"]
    original_predictions = [
        row["prediction"]
        for row in original_model.transform(test_inputs)
        .select("prediction")
        .collect()
    ]
    loaded_predictions = [
        row["prediction"]
        for row in loaded_model.transform(test_inputs)
        .select("prediction")
        .collect()
    ]

    assert loaded_predictions == pytest.approx(
        original_predictions,
        rel=1e-10,
        abs=1e-10,
    )

    changed_target = test_inputs.withColumn("traffic_volume", F.lit(999999))
    changed_predictions = [
        row["prediction"]
        for row in loaded_model.transform(changed_target)
        .select("prediction")
        .collect()
    ]
    assert changed_predictions == pytest.approx(
        loaded_predictions,
        rel=1e-10,
        abs=1e-10,
    )
    from models.evaluation import evaluate_regression

    metrics = evaluate_regression(loaded_model.transform(test_inputs))
    assert set(metrics) == {"mae", "rmse", "r2"}
    assert all(value >= 0 for value in (metrics["mae"], metrics["rmse"]))

    latest = project_data.agg(F.max("date_time").alias("latest")).first()["latest"]
    future = add_calendar_features(
        spark.createDataFrame(
            [
                (
                    latest + timedelta(hours=1),
                    280.0,
                    0.0,
                    0.0,
                    55,
                    "Clear",
                    "None",
                )
            ],
            [
                "date_time",
                "temp",
                "rain_1h",
                "snow_1h",
                "clouds_all",
                "weather_main",
                "holiday",
            ],
        )
    )
    result = predict_traffic(
        loaded_model,
        future,
        project_data.select("date_time", "traffic_volume"),
    ).first()

    assert result["prediction"] is not None
    assert result["traffic_volume_lag_1h"] == 352.0
    assert result["traffic_volume_lag_24h"] == 120.0


def test_regression_report_shows_baselines_with_working_links(
    persisted_models, tmp_path
) -> None:
    import re

    from models.baselines import HOUR_WEEKDAY_AVERAGE
    from models.evaluation import write_evaluation_artifacts

    def row(name, kind, mae, selected):
        return {
            "model": name,
            "kind": kind,
            "selected": selected,
            **{
                f"{split}_{metric}": value
                for split in ("validation", "test")
                for metric, value in (("mae", mae), ("rmse", mae), ("r2", 0.9))
            },
        }

    details = {"row_count": 1, "start": "a", "end": "b"}
    report_path = tmp_path / "summaries" / "report.md"
    write_evaluation_artifacts(
        results=[
            row(HOUR_WEEKDAY_AVERAGE, "baseline", 200.0, False),
            row("GBTRegressor", "model", 150.0, True),
        ],
        best_model_name="GBTRegressor",
        split_summary=dict.fromkeys(("train", "validation", "test"), details),
        best_test_predictions=persisted_models["loaded_regression"].transform(
            persisted_models["regression_test"]
        ),
        results_path=tmp_path / "results.csv",
        metrics_path=tmp_path / "metrics.json",
        report_path=report_path,
        figures_dir=tmp_path / "figures",
        random_seed=1,
        feature_importance={"hour": 0.25},
    )

    report = report_path.read_text(encoding="utf-8")
    assert "error is 25.0% lower" in report
    assert "| hour | 25.0% |" in report
    links = re.findall(r"!\[[^]]*\]\(([^)]+)\)", report)
    assert len(links) == 3
    assert all((report_path.parent / link).is_file() for link in links)
