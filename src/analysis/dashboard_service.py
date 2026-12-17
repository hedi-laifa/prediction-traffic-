"""Data and saved-model operations used by the Streamlit dashboard."""

import json
from datetime import date
from pathlib import Path
from typing import Any

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from data.congestion_features import (
    CongestionThresholds,
    add_congestion_target,
)
from data.feature_engineering import add_calendar_features
from data.holidays import NO_HOLIDAY_LABELS
from models.congestion_detection import predict_congestion
from models.prediction import load_saved_model
from config.settings import ProjectConfig
from utils.spark_session import create_spark_session


AUTOMATIC_HOLIDAY = "Automatic (from date)"

PREDICTION_INPUT_SCHEMA = StructType(
    [
        StructField("date_time", StringType(), False),
        StructField("temp", DoubleType(), True),
        StructField("rain_1h", DoubleType(), True),
        StructField("snow_1h", DoubleType(), True),
        StructField("clouds_all", IntegerType(), True),
        StructField("weather_main", StringType(), True),
        StructField("holiday", StringType(), True),
    ]
)

STREAM_OUTPUT_SCHEMA = StructType(
    [
        StructField("event_timestamp", StringType(), True),
        StructField("processing_timestamp", StringType(), True),
        StructField("traffic_data_mode", StringType(), True),
        StructField("traffic_volume", IntegerType(), True),
        StructField("predicted_traffic_volume", DoubleType(), True),
        StructField("predicted_congestion_level", StringType(), True),
        StructField("holiday", StringType(), True),
        StructField("temp", DoubleType(), True),
        StructField("rain_1h", DoubleType(), True),
        StructField("snow_1h", DoubleType(), True),
        StructField("clouds_all", IntegerType(), True),
        StructField("weather_main", StringType(), True),
        StructField("stream_batch_id", IntegerType(), True),
    ]
)


def create_dashboard_spark(config: ProjectConfig) -> SparkSession:
    """Create or reuse the configured local Spark session."""
    return create_spark_session(config.spark)


def load_cleaned_traffic(spark: SparkSession, input_path: Path) -> DataFrame:
    """Load cleaned Parquet and verify the columns used by dashboard pages."""
    input_path = input_path.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned traffic data not found: {input_path}. "
            "Run scripts\\preprocess_dataset.py first."
        )
    dataframe = spark.read.parquet(str(input_path)).cache()
    required = {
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
    }
    missing = sorted(required - set(dataframe.columns))
    if missing:
        dataframe.unpersist()
        raise ValueError(f"Cleaned dataset is missing dashboard columns: {missing}")
    return dataframe


def load_regression_model(model_path: Path) -> PipelineModel:
    """Load the saved regression model without fitting or retraining."""
    return load_saved_model(model_path)


def read_json_artifact(path: Path) -> dict[str, Any]:
    """Read an existing JSON artifact and report missing or invalid content."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation artifact not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        document = json.load(file)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in evaluation artifact: {path}")
    return document


def get_traffic_patterns(
    dataframe: DataFrame,
    thresholds: CongestionThresholds | None,
) -> dict[str, list[dict[str, Any]]]:
    """Aggregate once in Spark; pages filter these small tables instantly.

    Sums and counts are kept (not averages) so that years and day types can be
    combined correctly afterwards.
    """
    data = dataframe.withColumn("year", F.year("date_time"))
    measures = [
        F.sum("traffic_volume").alias("total"),
        F.count("traffic_volume").alias("count"),
    ]
    level_measures = []
    if thresholds is not None:
        data = add_congestion_target(data, thresholds)
        level_measures = [
            F.sum(F.when(F.col("congestion_level") == level, 1).otherwise(0)).alias(
                level
            )
            for level in ("Low", "Moderate", "High")
        ]
    rain = F.col("rain_1h")
    data = data.withColumn(
        "rainfall",
        F.when(rain == 0, "No rain")
        .when(rain <= 1, "Up to 1 mm")
        .when(rain <= 5, "1 to 5 mm")
        .when(rain > 5, "More than 5 mm"),
    )

    def grouped(*columns: str, extra: list[Any] | None = None) -> list[dict[str, Any]]:
        return [
            row.asDict()
            for row in data.groupBy(*columns)
            .agg(*measures, *(extra or []))
            .orderBy(*columns)
            .collect()
        ]

    weekly = (
        data.groupBy(F.date_trunc("week", "date_time").alias("week"))
        .agg(F.avg("traffic_volume").alias("average_traffic"))
        .orderBy("week")
        .select(F.date_format("week", "yyyy-MM-dd").alias("week_start"), "average_traffic")
        .collect()
    )
    return {
        "hours": grouped("year", "weekend", "day_of_week", "hour", extra=level_measures),
        "months": grouped("year", "weekend", "month"),
        "weather": grouped("year", "weekend", "weather_main"),
        "rainfall": grouped("year", "weekend", "rainfall"),
        "weekly": [row.asDict() for row in weekly],
    }


def get_usual_volumes(
    dataframe: DataFrame,
    training_end: str,
) -> dict[tuple[int, int], float]:
    """Average training volume for each (day_of_week, hour)."""
    rows = (
        dataframe.filter(F.col("date_time") <= F.to_timestamp(F.lit(training_end)))
        .groupBy("day_of_week", "hour")
        .agg(F.avg("traffic_volume").alias("average"))
        .collect()
    )
    return {(row["day_of_week"], row["hour"]): float(row["average"]) for row in rows}


def get_recorded_day(dataframe: DataFrame, day: date) -> list[dict[str, Any]]:
    """Return the recorded traffic and weather of every hour of one date."""
    return [
        row.asDict()
        for row in dataframe.filter(F.to_date("date_time") == F.lit(day))
        .select(
            "hour",
            "traffic_volume",
            "temp",
            "rain_1h",
            "snow_1h",
            "clouds_all",
            "weather_main",
            "holiday",
        )
        .orderBy("hour")
        .collect()
    ]


def predict_recorded_day(
    model: PipelineModel,
    dataframe: DataFrame,
    thresholds: CongestionThresholds,
    day: date,
) -> list[dict[str, Any]]:
    """Predict each hour of a recorded date from its earlier traffic."""
    rows = dataframe.filter(F.to_date("date_time") == F.lit(day))
    return [
        row.asDict()
        for row in predict_congestion(model, rows, thresholds, dataframe)
        .select(
            "hour",
            F.col("traffic_volume").alias("actual"),
            F.col("predicted_traffic_volume").alias("predicted"),
            F.col("predicted_congestion_level").alias("level"),
        )
        .orderBy("hour")
        .collect()
    ]


def get_input_options(dataframe: DataFrame) -> dict[str, Any]:
    """Read valid widget choices and date bounds from cleaned project data."""
    dates = dataframe.agg(
        F.to_date(F.min("date_time")).alias("start"),
        F.to_date(F.max("date_time")).alias("end"),
    ).first()
    if dates["start"] is None or dates["end"] is None:
        raise ValueError("No usable timestamps exist in the cleaned dataset.")
    weather_options = sorted(
        row["weather_main"]
        for row in dataframe.select("weather_main")
        .where(F.col("weather_main").isNotNull())
        .distinct()
        .collect()
    )
    holiday_options = sorted(
        row["holiday"]
        for row in dataframe.select("holiday")
        .where(F.col("holiday").isNotNull())
        .distinct()
        .collect()
    )
    holiday_by_date = {
        row["_date"]: row["holiday"]
        for row in dataframe.filter(
            F.col("holiday").isNotNull()
            & ~F.col("holiday").isin(*NO_HOLIDAY_LABELS)
        )
        .select(
            F.date_format("date_time", "yyyy-MM-dd").alias("_date"), "holiday"
        )
        .distinct()
        .collect()
    }
    return {
        "holiday_by_date": holiday_by_date,
        "first_date": dates["start"],
        "last_date": dates["end"],
        "weather_options": weather_options or ["Unknown"],
        "holiday_options": holiday_options or ["Unknown"],
    }


def resolve_holiday(
    choice: str,
    observation_date: date,
    holiday_by_date: dict[str, str],
) -> str:
    """Use the cleaned data's holiday for the date unless one was chosen."""
    if choice != AUTOMATIC_HOLIDAY:
        return choice
    return holiday_by_date.get(observation_date.isoformat(), "None")


def create_user_feature_row(
    spark: SparkSession,
    values: dict[str, Any],
    timestamp_format: str,
) -> DataFrame:
    """Create one Spark feature row and derive the same local calendar fields."""
    dataframe = spark.createDataFrame([values], schema=PREDICTION_INPUT_SCHEMA)
    timestamp = F.to_timestamp(F.col("date_time"), timestamp_format)
    return add_calendar_features(dataframe.withColumn("date_time", timestamp))


def run_congestion_prediction(
    model: PipelineModel,
    features: DataFrame,
    historical_data: DataFrame,
    thresholds: CongestionThresholds,
) -> dict[str, Any]:
    """Predict one scenario's volume and the congestion level it falls in."""
    result = predict_congestion(
        model, features, thresholds, historical_data
    ).select(
        "predicted_congestion_level",
        "predicted_traffic_volume",
        "traffic_volume_lag_1h",
        "traffic_volume_lag_24h",
    ).first()
    return result.asDict()


def read_latest_streaming_results(
    spark: SparkSession,
    output_path: Path,
    max_files: int = 50,
    max_rows: int = 500,
) -> list[dict[str, Any]]:
    """Read real JSON prediction outputs from the newest completed batches."""
    output_path = output_path.expanduser().resolve()
    if not output_path.is_dir():
        return []
    files = sorted(
        output_path.rglob("*.json"),
        key=lambda path: (path.parent.name, path.name),
        reverse=True,
    )[:max_files]
    if not files:
        return []
    dataframe = (
        spark.read.schema(STREAM_OUTPUT_SCHEMA)
        .option("mode", "PERMISSIVE")
        .json([str(path) for path in files])
    )
    rows = (
        dataframe.orderBy(
            F.col("stream_batch_id").desc(),
            F.col("event_timestamp").desc(),
        )
        .limit(max_rows)
        .collect()
    )
    return [row.asDict(recursive=True) for row in rows]
