"""Shared Spark session configuration."""

import logging

from pyspark.sql import SparkSession

from config.settings import SparkConfig


LOGGER = logging.getLogger(__name__)


def create_spark_session(config: SparkConfig) -> SparkSession:
    """Build a local Spark session using the supplied project settings."""
    LOGGER.info("Starting Spark application '%s'.", config.app_name)
    spark = (
        SparkSession.builder.appName(config.app_name)
        .master(config.master)
        .config("spark.sql.session.timeZone", config.session_timezone)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(config.log_level)
    return spark
