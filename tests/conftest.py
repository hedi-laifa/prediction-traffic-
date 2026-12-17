"""Shared pytest fixtures for project and Spark integration tests."""

import shutil
import sys
from datetime import datetime, timedelta
from importlib.util import find_spec
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
for search_path in (PROJECT_ROOT, SOURCE_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))


@pytest.fixture(scope="session")
def spark():
    blockers = []
    if sys.version_info[:2] != (3, 11):
        blockers.append("the project targets Python 3.11")
    if find_spec("pyspark") is None:
        blockers.append("PySpark from requirements.txt is not installed")
    if shutil.which("java") is None:
        blockers.append("JDK 17 is not available on PATH")
    if blockers:
        pytest.skip("Spark integration test prerequisites missing: " + "; ".join(blockers))

    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[1]")
        .appName("urban-traffic-pytest")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def project_data(spark):
    """Build deterministic rows with varied labels and complete lag columns."""
    rows = []
    start = datetime(2024, 1, 1)
    for index in range(36):
        timestamp = start + timedelta(hours=index)
        day_of_week = ((timestamp.weekday() + 1) % 7) + 1
        rows.append(
            (
                timestamp,
                index * 10 + index % 3,
                timestamp.hour,
                day_of_week,
                timestamp.month,
                day_of_week in (1, 7),
                270.0 + index % 15,
                float(index % 3),
                float(index % 2),
                40 + index % 60,
                ("Clear", "Clouds", "Rain")[index % 3],
                "None" if index % 2 else "US Labor Day",
                float((index - 1) * 10 + (index - 1) % 3) if index else None,
                float((index - 24) * 10 + (index - 24) % 3)
                if index >= 24
                else None,
            )
        )
    return spark.createDataFrame(
        rows,
        [
            "date_time",
            "traffic_volume",
            "hour",
            "day_of_week",
            "month",
            "weekend",
            "temp",
            "rain_1h",
            "snow_1h",
            "clouds_all",
            "weather_main",
            "holiday",
            "traffic_volume_lag_1h",
            "traffic_volume_lag_24h",
        ],
    )


@pytest.fixture(scope="session")
def persisted_models(spark, project_data, tmp_path_factory):
    """Fit small MLlib pipelines once and save/reload them for integration tests."""
    from data.congestion_features import (
        add_congestion_target,
        derive_training_thresholds,
    )
    from data.feature_engineering import (
        add_calendar_categories,
        prepare_model_inputs,
    )
    from data.historical_features import add_historical_traffic_features
    from models.classification_training import fit_congestion_classifier
    from models.prediction import load_saved_model
    from models.traffic_prediction import (
        _build_pipeline,
        _candidate_estimators,
        chronological_split,
    )

    model_root = tmp_path_factory.mktemp("persisted-models")
    regression_features = prepare_model_inputs(
        add_historical_traffic_features(project_data)
    )
    regression_splits = chronological_split(
        regression_features,
        train_fraction=0.75,
        validation_fraction=0.1,
    )
    regression_model = _build_pipeline(_candidate_estimators(7)[0]).fit(
        regression_splits.train
    )
    regression_path = model_root / "traffic-regression"
    regression_model.write().save(str(regression_path))

    training = project_data.filter(
        project_data.date_time < datetime(2024, 1, 1, 12)
    )
    thresholds, _ = derive_training_thresholds(training)
    classifier_training = add_congestion_target(
        add_calendar_categories(training),
        thresholds,
    )
    classifier_model = fit_congestion_classifier(classifier_training, random_seed=7)

    return {
        "regression": regression_model,
        "loaded_regression": load_saved_model(regression_path),
        "regression_path": regression_path,
        "regression_test": regression_splits.test,
        "classifier": classifier_model,
        "thresholds": thresholds,
    }
