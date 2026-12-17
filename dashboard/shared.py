"""Cached project resources and common states used by the dashboard pages."""

import csv
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
for search_path in (PROJECT_ROOT, SOURCE_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from analysis.dashboard_service import (  # noqa: E402
    create_dashboard_spark,
    get_input_options,
    get_recorded_day,
    get_traffic_patterns,
    get_usual_volumes,
    load_cleaned_traffic,
    load_regression_model,
    predict_recorded_day,
    read_json_artifact,
)
from config.settings import (  # noqa: E402
    ProjectConfig,
    load_config,
    resolve_dataset_path,
)
from data.congestion_features import (  # noqa: E402
    CongestionThresholds,
    load_congestion_thresholds,
)
from pyspark.ml import PipelineModel  # noqa: E402
from pyspark.sql import DataFrame, SparkSession  # noqa: E402


LOGGER = logging.getLogger(__name__)
RULE_AVERAGE = "Baseline: average for hour and weekday"


@st.cache_resource(show_spinner=False)
def get_config() -> ProjectConfig:
    return load_config()


@st.cache_resource(show_spinner="Starting Spark…")
def get_spark() -> SparkSession:
    return create_dashboard_spark(get_config())


@st.cache_resource(show_spinner="Loading traffic data…")
def get_cleaned_data() -> DataFrame:
    return load_cleaned_traffic(
        get_spark(), resolve_dataset_path(get_config().preprocessing.output_path)
    )


@st.cache_resource(show_spinner="Loading the saved model…")
def get_regression_model() -> PipelineModel:
    get_spark()
    return load_regression_model(
        resolve_dataset_path(get_config().modeling.model_path)
    )


@st.cache_data(ttl=300, show_spinner=False)
def get_thresholds() -> CongestionThresholds | None:
    config = get_config()
    return load_congestion_thresholds(
        resolve_dataset_path(config.classification.metadata_path),
        resolve_dataset_path(config.classification.results_path),
    )


@st.cache_data(ttl=600, show_spinner="Summarizing traffic with Spark…")
def get_patterns() -> dict[str, pd.DataFrame]:
    """Small aggregated tables; the full dataset never leaves Spark."""
    patterns = get_traffic_patterns(get_cleaned_data(), get_thresholds())
    return {name: pd.DataFrame(rows) for name, rows in patterns.items()}


@st.cache_data(ttl=600, show_spinner=False)
def get_form_options() -> dict[str, Any]:
    return get_input_options(get_cleaned_data())


@st.cache_data(ttl=600, show_spinner=False)
def get_usual() -> dict[tuple[int, int], float]:
    metrics = get_artifact(get_config().modeling.metrics_path)
    if metrics is None:
        return {}
    return get_usual_volumes(
        get_cleaned_data(), metrics["split_summary"]["train"]["end"]
    )


@st.cache_data(ttl=600, show_spinner=False)
def get_day(day: date) -> list[dict[str, Any]]:
    return get_recorded_day(get_cleaned_data(), day)


@st.cache_data(ttl=600, show_spinner="Predicting the whole day…")
def get_day_predictions(day: date) -> pd.DataFrame:
    thresholds = get_thresholds()
    if thresholds is None:
        raise FileNotFoundError("Congestion thresholds are missing.")
    return pd.DataFrame(
        predict_recorded_day(
            get_regression_model(), get_cleaned_data(), thresholds, day
        )
    )


@st.cache_data(ttl=60, show_spinner=False)
def get_artifact(configured_path: str) -> dict[str, Any] | None:
    """Read a saved JSON result, or return None when it does not exist yet."""
    try:
        return read_json_artifact(resolve_dataset_path(configured_path))
    except FileNotFoundError:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def get_recorded_stream() -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Load the saved full-test streaming run written by evaluate_stream.py."""
    folder = resolve_dataset_path(get_config().streaming.report_path)
    predictions = folder / "stream_predictions.csv"
    metrics = folder / "stream_metrics.json"
    if not predictions.is_file() or not metrics.is_file():
        return None
    with predictions.open(encoding="utf-8", newline="") as file:
        data = pd.DataFrame(list(csv.DictReader(file)))
    return (
        pd.DataFrame(
            {
                "time": pd.to_datetime(data["event_timestamp"]),
                "actual": data["traffic_volume"].astype(float),
                "predicted": data["predicted_traffic_volume"].astype(float),
                "level": data["predicted_congestion_level"],
                "batch": data["stream_batch_id"].astype(int),
            }
        ),
        read_json_artifact(metrics),
    )


def average_by(data: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """Combine stored sums and counts into correct averages."""
    result = data.groupby(list(columns), as_index=False)[["total", "count"]].sum()
    result["volume"] = result["total"] / result["count"]
    return result


def missing_step(what: str, *commands: str) -> None:
    """Explain which project step creates a missing result."""
    st.warning(f"{what} is missing. Run this from the project folder, then refresh:")
    st.code("\n".join(commands), language="powershell")


def page_needs_data() -> bool:
    """Check that cleaned data loads; otherwise say how to create it."""
    try:
        get_cleaned_data()
    except FileNotFoundError:
        missing_step("The cleaned traffic data", "python scripts\\preprocess_dataset.py")
        return False
    except Exception as error:
        LOGGER.exception("The dashboard could not load traffic data.")
        st.error(f"Spark could not load the traffic data: {error}")
        st.markdown("Check the Java and Hadoop steps in `docs/windows-setup.md`.")
        return False
    return True


def regression_rows(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["model"]: row for row in metrics["results"]}


MODEL_NAMES = {
    RULE_AVERAGE: "Rule: average for that hour and weekday",
    "Baseline: same hour last week": "Rule: same hour last week",
    "Baseline: previous hour": "Rule: previous hour",
    "LinearRegression": "Linear regression",
    "RandomForestRegressor": "Random forest",
    "GBTRegressor": "Gradient-boosted trees",
}


def model_name(name: str) -> str:
    return MODEL_NAMES.get(name, name.replace("Baseline: ", "Rule: "))
