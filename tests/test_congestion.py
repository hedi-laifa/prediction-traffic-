"""Training-only thresholds, congestion levels, and method comparison."""


def test_training_thresholds_and_comparison_classifier(
    project_data, persisted_models
) -> None:
    from datetime import datetime

    from data.congestion_features import (
        CongestionThresholds,
        add_congestion_target,
        derive_training_thresholds,
    )
    from data.feature_engineering import add_calendar_categories
    from models.classification_evaluation import evaluate_classifier
    from pyspark.sql import functions as F

    boundary = F.lit(datetime(2024, 1, 1, 12))
    training = project_data.filter(project_data.date_time < boundary)
    validation = project_data.filter(project_data.date_time >= boundary)
    thresholds, distribution = derive_training_thresholds(training)

    assert distribution["training_row_count"] == training.count()
    assert thresholds.moderate_upper <= training.agg(
        {"traffic_volume": "max"}
    ).first()[0]
    assert validation.agg({"traffic_volume": "max"}).first()[0] > (
        thresholds.moderate_upper
    )
    validation_labels = add_congestion_target(
        add_calendar_categories(validation),
        persisted_models["thresholds"],
    )
    evaluation = evaluate_classifier(
        persisted_models["classifier"].transform(validation_labels)
    )
    assert set(evaluation) >= {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "confusion_matrix",
    }
    assert (
        sum(evaluation["confusion_matrix"]["actual_support"])
        == validation.count()
    )
    assert validation.count() > 0

    boundary_rows = add_congestion_target(
        project_data.sparkSession.createDataFrame(
            [(10,), (11,), (20,), (21,)],
            ["traffic_volume"],
        ),
        CongestionThresholds(low_upper=10, moderate_upper=20),
    ).orderBy("traffic_volume").select("congestion_level").collect()
    assert [row["congestion_level"] for row in boundary_rows] == [
        "Low",
        "Moderate",
        "Moderate",
        "High",
    ]

    # Changing the actual volume must not change the classifier's answer.
    changed = validation_labels.withColumn("traffic_volume", F.lit(999999))

    def answers(dataframe) -> list[float]:
        rows = persisted_models["classifier"].transform(dataframe)
        return [row["prediction"] for row in rows.orderBy("date_time").collect()]

    assert answers(changed) == answers(validation_labels)


def test_congestion_level_follows_predicted_volume_not_actual(
    project_data, persisted_models
) -> None:
    from data.congestion_features import CongestionThresholds
    from models.congestion_detection import (
        add_predicted_congestion,
        predict_congestion,
    )
    from pyspark.sql import functions as F

    thresholds = CongestionThresholds(low_upper=10, moderate_upper=20)
    levels = add_predicted_congestion(
        project_data.sparkSession.createDataFrame(
            [(1, 10.0), (2, 10.5), (3, 20.0), (4, 20.1), (5, None)],
            "id int, predicted_traffic_volume double",
        ),
        thresholds,
    ).orderBy("id").collect()
    assert [row["predicted_congestion_level"] for row in levels] == [
        "Low",
        "Moderate",
        "Moderate",
        "High",
        "Unknown",
    ]

    def predicted(dataframe):
        rows = predict_congestion(
            persisted_models["loaded_regression"],
            dataframe,
            persisted_models["thresholds"],
            project_data.select("date_time", "traffic_volume"),
        ).orderBy("date_time").collect()
        return [row["predicted_congestion_level"] for row in rows]

    changed = project_data.withColumn("traffic_volume", F.lit(999999))
    assert predicted(changed) == predicted(project_data)


def test_thresholds_load_from_json_and_reject_invalid_values(tmp_path) -> None:
    import json

    import pytest

    from data.congestion_features import load_congestion_thresholds

    missing = tmp_path / "missing.json"
    saved = tmp_path / "saved.json"
    assert load_congestion_thresholds(missing) is None

    saved.write_text(
        json.dumps({"thresholds": {"low_upper": 5, "moderate_upper": 9}}),
        encoding="utf-8",
    )
    thresholds = load_congestion_thresholds(missing, saved)
    assert (thresholds.low_upper, thresholds.moderate_upper) == (5.0, 9.0)

    saved.write_text(
        json.dumps({"thresholds": {"low_upper": 9, "moderate_upper": 5}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid congestion thresholds"):
        load_congestion_thresholds(saved)


def test_congestion_report_compares_methods_with_working_links(
    project_data, persisted_models, tmp_path
) -> None:
    import re

    from data.congestion_features import (
        add_congestion_target,
        derive_training_thresholds,
    )
    from models.classification_evaluation import (
        class_distribution,
        evaluate_classifier,
        write_classification_artifacts,
    )
    from pyspark.sql import functions as F

    thresholds, distribution = derive_training_thresholds(project_data)
    labeled = add_congestion_target(project_data, thresholds)
    perfect = evaluate_classifier(labeled.withColumn("prediction", F.col("label")))
    always_low = evaluate_classifier(labeled.withColumn("prediction", F.lit(0.0)))

    assert perfect["macro_f1"] == 1.0
    assert always_low["recall_by_class"] == {"Low": 1.0, "Moderate": 0.0, "High": 0.0}

    details = {"row_count": 36, "start": "a", "end": "b"}
    counts = class_distribution(labeled)
    report_path = tmp_path / "summaries" / "report.md"
    document = write_classification_artifacts(
        thresholds={
            "low_upper": thresholds.low_upper,
            "moderate_upper": thresholds.moderate_upper,
        },
        training_distribution=distribution,
        split_summary=dict.fromkeys(("train", "validation", "test"), details),
        class_counts=dict.fromkeys(("train", "validation", "test"), counts),
        methods=[
            {
                "method": name,
                "uses_recent_traffic": False,
                "validation": scores,
                "test": scores,
            }
            for name, scores in (("Rule", always_low), ("Used", perfect))
        ],
        results_path=tmp_path / "results.json",
        results_csv_path=tmp_path / "results.csv",
        report_path=report_path,
        figures_dir=tmp_path / "figures",
    )

    assert document["model"] == document["best_method_on_validation"] == "Used"
    report = report_path.read_text(encoding="utf-8")
    links = re.findall(r"!\[[^]]*\]\(([^)]+)\)", report)
    assert len(links) == 3
    assert all((report_path.parent / link).is_file() for link in links)
