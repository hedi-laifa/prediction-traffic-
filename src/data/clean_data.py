"""PySpark cleaning, feature preparation, and reporting for traffic data."""

import json
import logging
from pathlib import Path
from typing import Any

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, FloatType

from data.load_data import TRAFFIC_SCHEMA, load_traffic_data
from data.feature_engineering import add_calendar_features
from utils.report_links import project_path
from data.holidays import (
    MISSING_HOLIDAY_DATES,
    NO_HOLIDAY_LABELS,
    apply_holiday_labels,
    build_holiday_calendar,
)


LOGGER = logging.getLogger(__name__)

NUMERIC_WEATHER_COLUMNS = ("temp", "rain_1h", "snow_1h", "clouds_all")
CATEGORICAL_COLUMNS = ("holiday", "weather_main", "weather_description")
REQUIRED_COLUMNS = tuple(field.name for field in TRAFFIC_SCHEMA.fields)

# Hourly rain above this is physically implausible (the file contains 9831.3 mm).
MAX_HOURLY_RAIN_MM = 200.0

# Lower rank = more severe. Used to keep one weather row per hour.
WEATHER_SEVERITY = {
    "Thunderstorm": 0,
    "Squall": 0,
    "Snow": 1,
    "Rain": 2,
    "Drizzle": 3,
    "Fog": 4,
    "Mist": 5,
    "Haze": 6,
    "Smoke": 7,
    "Clouds": 8,
    "Clear": 9,
}


def _is_non_finite(column: str) -> Column:
    value = F.col(column)
    return F.isnan(value) | (F.abs(value) == F.lit(float("inf")))



def _invalid_value_conditions() -> dict[str, Column]:
    """Build Spark expressions only after a Spark context exists."""
    return {
        "temp": _is_non_finite("temp") | (F.col("temp") <= 0),
        "rain_1h": _is_non_finite("rain_1h")
        | (F.col("rain_1h") < 0)
        | (F.col("rain_1h") > MAX_HOURLY_RAIN_MM),
        "snow_1h": _is_non_finite("snow_1h") | (F.col("snow_1h") < 0),
        "clouds_all": (F.col("clouds_all") < 0) | (F.col("clouds_all") > 100),
        "traffic_volume": F.col("traffic_volume") < 0,
    }


def inspect_missing_values(dataframe: DataFrame) -> dict[str, int]:
    """Count nulls and floating-point NaNs for every column in one aggregation."""
    counts = dataframe.agg(
        *[
            F.sum(
                F.when(
                    F.col(column).isNull()
                    | (
                        F.isnan(F.col(column))
                        if isinstance(
                            dataframe.schema[column].dataType,
                            (DoubleType, FloatType),
                        )
                        else F.lit(False)
                    ),
                    1,
                ).otherwise(0)
            ).alias(column)
            for column in dataframe.columns
        ]
    ).first()
    return {column: int(counts[column] or 0) for column in dataframe.columns}


def normalize_invalid_measurements(dataframe: DataFrame) -> DataFrame:
    """Replace invalid measured values with nulls before causal imputation."""
    for column, condition in _invalid_value_conditions().items():
        column_type = dataframe.schema[column].dataType
        dataframe = dataframe.withColumn(
            column,
            F.when(condition, F.lit(None).cast(column_type)).otherwise(
                F.col(column)
            ),
        )
    return dataframe


def parse_traffic_timestamps(
    dataframe: DataFrame,
    timestamp_format: str,
) -> DataFrame:
    """Parse source event time using the configured Spark timestamp format."""
    return dataframe.withColumn(
        "_parsed_date_time",
        F.try_to_timestamp(F.trim(F.col("date_time")), F.lit(timestamp_format)),
    )


def normalize_categorical_values(dataframe: DataFrame) -> DataFrame:
    """Trim weather/holiday labels and make blank categories explicit."""
    for column in CATEGORICAL_COLUMNS:
        dataframe = dataframe.withColumn(
            column,
            F.when(
                F.col(column).isNull() | (F.trim(F.col(column)) == ""),
                F.lit("Unknown"),
            ).otherwise(F.trim(F.col(column))),
        )
    return dataframe


def keep_one_row_per_hour(dataframe: DataFrame) -> DataFrame:
    """Keep the most severe weather row of each hour, independent of input order.

    Repeated hours carry the same traffic volume and differ only in weather. If
    volumes ever disagree, stop: choosing one silently would alter the target.
    """
    conflicts = (
        dataframe.groupBy("date_time")
        .agg(F.countDistinct("traffic_volume").alias("_volumes"))
        .filter(F.col("_volumes") > 1)
        .count()
    )
    if conflicts:
        raise ValueError(
            f"{conflicts} hour(s) have conflicting traffic_volume values; "
            "cannot keep one row per hour safely."
        )

    severity = F.lit(len(WEATHER_SEVERITY))
    for name, rank in WEATHER_SEVERITY.items():
        severity = F.when(F.col("weather_main") == name, F.lit(rank)).otherwise(
            severity
        )
    priority = Window.partitionBy("date_time").orderBy(
        F.col("traffic_volume").isNull(),
        severity,
        F.desc_nulls_last("rain_1h"),
        F.desc_nulls_last("snow_1h"),
        F.desc_nulls_last("clouds_all"),
        F.desc_nulls_last("temp"),
        "weather_main",
        "weather_description",
    )
    return (
        dataframe.withColumn("_priority", F.row_number().over(priority))
        .filter(F.col("_priority") == 1)
        .drop("_priority")
    )


def count_duplicate_records(dataframe: DataFrame) -> int:
    """Count extra exact duplicate rows, considering every source column."""
    return dataframe.count() - dataframe.dropDuplicates().count()


def count_invalid_values(dataframe: DataFrame) -> dict[str, int]:
    """Count values outside the documented physical/data ranges."""
    invalid_value_conditions = _invalid_value_conditions()
    counts = dataframe.agg(
        *[
            F.sum(F.when(condition, 1).otherwise(0)).alias(column)
            for column, condition in invalid_value_conditions.items()
        ]
    ).first()
    return {
        column: int(counts[column] or 0)
        for column in invalid_value_conditions
    }


def _validate_columns(dataframe: DataFrame) -> None:
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required UCI columns: {missing_columns}")


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _write_report(report: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")


def preprocess_traffic_data(
    spark: SparkSession,
    input_path: Path,
    output_path: Path,
    report_path: Path,
    header: bool,
    timestamp_format: str,
) -> dict[str, Any]:
    """Clean UCI observations, write Parquet, and create a JSON audit report."""
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    report_path = report_path.resolve()
    if _paths_overlap(input_path, output_path):
        raise ValueError("Input and Parquet output paths must not overlap.")
    if _paths_overlap(input_path, report_path):
        raise ValueError("Input and report paths must not overlap.")
    if _paths_overlap(output_path, report_path):
        raise ValueError("Parquet output and report paths must not overlap.")

    source_df = load_traffic_data(
        spark, input_path, header, timestamp_format
    ).cache()
    deduplicated_df = None
    hourly_df = None
    try:
        _validate_columns(source_df)
        source_row_count = source_df.count()
        missing_before_cleaning = inspect_missing_values(source_df)
        duplicate_records_removed = count_duplicate_records(source_df)

        LOGGER.info(
            "Source rows: %d; null values and exact duplicate records inspected.",
            source_row_count,
        )
        deduplicated_df = source_df.dropDuplicates().cache()
        deduplicated_row_count = deduplicated_df.count()
        invalid_value_counts = count_invalid_values(deduplicated_df)

        normalized_categories = {
            column: deduplicated_df.filter(
                F.col(column).isNull() | (F.trim(F.col(column)) == "")
            ).count()
            for column in CATEGORICAL_COLUMNS
        }

        parsed_df = parse_traffic_timestamps(
            deduplicated_df,
            timestamp_format,
        )
        invalid_timestamp_records = parsed_df.filter(
            F.col("date_time").isNotNull()
            & (F.trim(F.col("date_time")) != "")
            & F.col("_parsed_date_time").isNull()
        ).count()
        timestamp_records_removed = parsed_df.filter(
            F.col("_parsed_date_time").isNull()
        ).count()
        valid_timestamp_df = (
            parsed_df.filter(F.col("_parsed_date_time").isNotNull())
            .drop("date_time")
            .withColumnRenamed("_parsed_date_time", "date_time")
        )

        cleaned_df = normalize_invalid_measurements(valid_timestamp_df)
        cleaned_df = normalize_categorical_values(cleaned_df)

        # Label whole holiday dates first, so no label depends on the kept row.
        cleaned_df = apply_holiday_labels(
            cleaned_df, build_holiday_calendar(cleaned_df)
        )
        rows_before_hourly_selection = cleaned_df.count()
        cleaned_df = keep_one_row_per_hour(cleaned_df).cache()
        hourly_df = cleaned_df
        repeated_hour_rows_removed = (
            rows_before_hourly_selection - cleaned_df.count()
        )

        missing_after_validation = inspect_missing_values(cleaned_df)
        weather_window = Window.orderBy("date_time").rowsBetween(
            Window.unboundedPreceding, Window.currentRow
        )
        for column in NUMERIC_WEATHER_COLUMNS:
            cleaned_df = cleaned_df.withColumn(
                column,
                F.last(F.col(column), ignorenulls=True).over(weather_window),
            )
        missing_after_causal_fill = inspect_missing_values(cleaned_df)
        numeric_weather_forward_fill_counts = {
            column: (
                missing_after_validation[column]
                - missing_after_causal_fill[column]
            )
            for column in NUMERIC_WEATHER_COLUMNS
        }

        missing_target_records = cleaned_df.filter(
            F.col("traffic_volume").isNull()
        ).count()
        cleaned_df = cleaned_df.filter(F.col("traffic_volume").isNotNull())

        cleaned_df = add_calendar_features(cleaned_df)
        output_row_count = cleaned_df.count()
        holiday_summary = cleaned_df.filter(
            ~F.col("holiday").isin(*NO_HOLIDAY_LABELS)
        ).agg(
            F.count("*").alias("hours"),
            F.countDistinct(F.to_date("date_time")).alias("dates"),
        ).first()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Writing %d cleaned rows to %s.", output_row_count, output_path)
        cleaned_df.write.mode("overwrite").parquet(str(output_path))

        report: dict[str, Any] = {
            "dataset": "UCI Metro Interstate Traffic Volume (ID 492)",
            "input_path": project_path(input_path),
            "output_path": project_path(output_path),
            "source_row_count": source_row_count,
            "duplicate_records_removed": duplicate_records_removed,
            "deduplicated_row_count": deduplicated_row_count,
            "repeated_hour_rows_removed": repeated_hour_rows_removed,
            "holiday_hours_labelled": int(holiday_summary["hours"]),
            "holiday_dates_labelled": int(holiday_summary["dates"]),
            "holiday_dates_added_from_calendar": MISSING_HOLIDAY_DATES,
            "missing_values_before_cleaning": missing_before_cleaning,
            "invalid_value_counts": invalid_value_counts,
            "invalid_timestamp_records": invalid_timestamp_records,
            "timestamp_records_removed": timestamp_records_removed,
            "missing_values_after_validation": missing_after_validation,
            "missing_values_after_causal_weather_fill": missing_after_causal_fill,
            "blank_or_null_categorical_values_normalized": normalized_categories,
            "numeric_weather_forward_fill_counts": (
                numeric_weather_forward_fill_counts
            ),
            "missing_or_invalid_traffic_volume_records_removed": (
                missing_target_records
            ),
            "output_row_count": output_row_count,
            "output_columns": cleaned_df.columns,
            "decisions": {
                "duplicates": (
                    "Remove exact full-row duplicates, then keep one row per "
                    "date_time. Repeated hours have the same traffic_volume and "
                    "differ only in weather, so the most severe weather_main is "
                    "kept (Thunderstorm/Squall, Snow, Rain, Drizzle, Fog, Mist, "
                    "Haze, Smoke, Clouds, Clear). Ties use most rain, snow, "
                    "clouds, highest temperature, then alphabetical order. "
                    "Conflicting volumes stop the run."
                ),
                "holidays": (
                    "The source labels only the midnight row. The label is copied "
                    "to every hour of that date. Three federal holidays without a "
                    "midnight row are added from a documented list."
                ),
                "invalid_values": (
                    "Treat non-positive Kelvin temperatures, negative precipitation, "
                    f"hourly rain above {MAX_HOURLY_RAIN_MM:g} mm, "
                    "cloud cover outside 0-100%, non-finite weather measurements, "
                    "and negative traffic counts as invalid; set invalid values to "
                    "null before imputing weather fields."
                ),
                "weather_imputation": (
                    "Forward-fill missing or invalid weather measurements from the "
                    "most recent valid row at or before the timestamp. This uses no "
                    "later observations. Leading missing values without a prior valid "
                    "measurement remain null and are reported rather than filled from "
                    "the future or from a full-dataset statistic."
                ),
                "categorical_values": (
                    "Trim whitespace and replace blank or null holiday/weather labels "
                    "with 'Unknown'; retain the original categorical text rather than "
                    "fitting encoders before a train/test split."
                ),
                "timestamp_values": (
                    "Parse date_time using the configured format and remove rows with "
                    "missing or unparseable timestamps because requested temporal "
                    "features cannot be derived from them."
                ),
                "traffic_volume": (
                    "Do not impute the target. Remove rows with missing or invalid "
                    "traffic_volume because inventing the observed target would distort "
                    "later supervised training and evaluation."
                ),
                "temporal_features": (
                    "Derive hour, day-of-month, month, Spark day_of_week "
                    "(1=Sunday through 7=Saturday), and weekend from date_time only. "
                    "No lagged, rolling, or future-derived information is added."
                ),
                "raw_data": "Input CSV is read-only and is never modified.",
            },
        }
        _write_report(report, report_path)
        LOGGER.info("Preprocessing report written to %s.", report_path)
        return report
    finally:
        if hourly_df is not None:
            hourly_df.unpersist()
        if deduplicated_df is not None:
            deduplicated_df.unpersist()
        source_df.unpersist()
