"""PySpark schema and CSV loading helpers for the UCI traffic dataset."""

import logging
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

LOGGER = logging.getLogger(__name__)

TRAFFIC_SCHEMA = StructType(
    [
        StructField("holiday", StringType(), True),
        StructField("temp", DoubleType(), True),
        StructField("rain_1h", DoubleType(), True),
        StructField("snow_1h", DoubleType(), True),
        StructField("clouds_all", IntegerType(), True),
        StructField("weather_main", StringType(), True),
        StructField("weather_description", StringType(), True),
        StructField("date_time", StringType(), True),
        StructField("traffic_volume", IntegerType(), True),
    ]
)


def load_traffic_data(
    spark: SparkSession,
    dataset_path: Path,
    header: bool,
    timestamp_format: str,
) -> DataFrame:
    """Load the compressed or plain CSV as a Spark DataFrame."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    LOGGER.info("Loading dataset from %s.", dataset_path)
    return (
        spark.read.format("csv")
        .option("header", str(header).lower())
        .option("timestampFormat", timestamp_format)
        .option("mode", "PERMISSIVE")
        .schema(TRAFFIC_SCHEMA)
        .load(str(dataset_path))
    )
