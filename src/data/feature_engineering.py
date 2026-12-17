"""Shared model input validation and deterministic feature preparation."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


LABEL_COLUMN = "traffic_volume"
NUMERIC_WEATHER_COLUMNS = (
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
)
NUMERIC_FEATURE_COLUMNS = NUMERIC_WEATHER_COLUMNS + (
    "traffic_volume_lag_1h",
    "traffic_volume_lag_24h",
)
CATEGORICAL_INPUT_COLUMNS = (
    "hour_category",
    "day_of_week_category",
    "month_category",
    "weekend_category",
    "weather_main",
    "holiday",
)
REQUIRED_INPUT_COLUMNS = {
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
}


def prepare_model_inputs(
    dataframe: DataFrame,
    require_label: bool = True,
) -> DataFrame:
    """Validate source fields and derive categorical versions of calendar fields."""
    required_columns = set(REQUIRED_INPUT_COLUMNS)
    if not require_label:
        required_columns.discard("traffic_volume")
        required_columns.discard("date_time")
    missing_columns = sorted(required_columns - set(dataframe.columns))
    if missing_columns:
        raise ValueError(f"Cleaned dataset is missing model columns: {missing_columns}")

    required_non_null_columns = [
        "hour",
        "day_of_week",
        "month",
        "weekend",
    ]
    if require_label:
        required_non_null_columns.extend(
            [
                "date_time",
                "traffic_volume",
            ]
        )
    null_conditions = [
        F.sum(F.when(F.col(column).isNull(), 1).otherwise(0)).alias(column)
        for column in required_non_null_columns
    ]
    null_counts = dataframe.agg(*null_conditions).first()
    invalid_nulls = {
        column: int(null_counts[column] or 0)
        for column in required_non_null_columns
        if null_counts[column]
    }
    if invalid_nulls:
        raise ValueError(
            "Cleaned dataset has nulls in required time/target fields: "
            f"{invalid_nulls}"
        )

    return add_calendar_categories(dataframe)


def add_calendar_categories(dataframe: DataFrame) -> DataFrame:
    """Create string versions of calendar fields for Spark ML categoricals."""
    return (
        dataframe.withColumn("hour_category", F.col("hour").cast("string"))
        .withColumn("day_of_week_category", F.col("day_of_week").cast("string"))
        .withColumn("month_category", F.col("month").cast("string"))
        .withColumn("weekend_category", F.col("weekend").cast("string"))
    )


def add_calendar_features(dataframe: DataFrame) -> DataFrame:
    """Derive the shared local calendar features from ``date_time``."""
    return (
        dataframe.withColumn("hour", F.hour("date_time"))
        .withColumn("day", F.dayofmonth("date_time"))
        .withColumn("month", F.month("date_time"))
        .withColumn("day_of_week", F.dayofweek("date_time"))
        .withColumn("weekend", F.dayofweek("date_time").isin(1, 7))
    )
