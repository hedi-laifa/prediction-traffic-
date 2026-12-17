"""Structured Streaming inference for simulated traffic observations."""

import logging
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQuery
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from config.settings import StreamingConfig
from data.clean_data import (
    normalize_categorical_values,
    normalize_invalid_measurements,
    parse_traffic_timestamps,
)
from data.feature_engineering import (
    add_calendar_categories,
    add_calendar_features,
)
from data.historical_features import add_historical_traffic_features
from data.holidays import apply_holiday_labels, build_holiday_calendar
from data.congestion_features import (
    CongestionThresholds,
    load_congestion_thresholds,
)
from models.congestion_detection import add_predicted_congestion
from models.prediction import load_saved_model


LOGGER = logging.getLogger(__name__)

STREAM_SCHEMA = StructType(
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
        StructField("_corrupt_record", StringType(), True),
    ]
)

OUTPUT_COLUMNS = (
    "event_timestamp",
    "processing_timestamp",
    "traffic_data_mode",
    "traffic_volume",
    "predicted_traffic_volume",
    "predicted_congestion_level",
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "stream_batch_id",
)


def load_stream_resources(
    regression_model_path: Path,
    thresholds_path: Path,
) -> tuple[PipelineModel, CongestionThresholds]:
    """Load the regression model and the saved congestion thresholds."""
    thresholds = load_congestion_thresholds(thresholds_path)
    if thresholds is None:
        raise FileNotFoundError(
            f"Saved congestion thresholds not found: {thresholds_path}. "
            "Run scripts/train_congestion_classifier.py first."
        )
    return load_saved_model(regression_model_path), thresholds


def _clean_and_engineer(
    batch_df: DataFrame,
    history_df: DataFrame,
) -> DataFrame:
    """Prepare a parsed micro-batch with the shared training feature rules."""
    valid = (
        batch_df.filter(
            F.col("_corrupt_record").isNull()
            & F.col("_parsed_date_time").isNotNull()
        )
        .drop("_corrupt_record", "date_time")
        .withColumnRenamed("_parsed_date_time", "date_time")
    )
    valid = normalize_invalid_measurements(valid)
    valid = normalize_categorical_values(valid)
    # Midnight may have arrived in an earlier batch, so also use known history.
    valid = apply_holiday_labels(
        valid, build_holiday_calendar(history_df, valid)
    )
    valid = add_calendar_features(valid)
    lagged = add_historical_traffic_features(valid, history_df)
    return add_calendar_categories(lagged)


def _score_micro_batch(
    batch_df: DataFrame,
    batch_id: int,
    history_df: DataFrame,
    regression_model: PipelineModel,
    thresholds: CongestionThresholds,
    timestamp_format: str,
    output_path: Path,
) -> None:
    """Log and skip malformed rows; fail the query on inference or write errors."""
    parsed = parse_traffic_timestamps(batch_df, timestamp_format).cache()
    try:
        corrupt = F.col("_corrupt_record").isNotNull()
        invalid_timestamp = (
            F.col("_corrupt_record").isNull()
            & F.col("_parsed_date_time").isNull()
        )
        counts = parsed.agg(
            F.sum(F.when(corrupt, 1).otherwise(0)).alias("malformed"),
            F.sum(F.when(invalid_timestamp, 1).otherwise(0)).alias(
                "invalid_timestamp"
            ),
            F.sum(
                F.when(
                    F.col("_corrupt_record").isNull()
                    & F.col("_parsed_date_time").isNotNull(),
                    1,
                ).otherwise(0)
            ).alias("valid"),
        ).first()
        malformed_count = int(counts["malformed"] or 0)
        invalid_timestamp_count = int(counts["invalid_timestamp"] or 0)
        valid_count = int(counts["valid"] or 0)
        if malformed_count:
            LOGGER.warning(
                "Micro-batch %d: skipped %d malformed JSON record(s).",
                batch_id,
                malformed_count,
            )
        if invalid_timestamp_count:
            LOGGER.warning(
                "Micro-batch %d: skipped %d record(s) with missing or invalid "
                "date_time values.",
                batch_id,
                invalid_timestamp_count,
            )
        if not valid_count:
            LOGGER.warning(
                "Micro-batch %d contained no valid observations; no output written.",
                batch_id,
            )
            return

        features = _clean_and_engineer(
            parsed,
            history_df,
        )
        regression_predictions = regression_model.transform(features).withColumnRenamed(
            "prediction",
            "predicted_traffic_volume",
        )
        predictions = (
            add_predicted_congestion(regression_predictions, thresholds)
            .withColumnRenamed("date_time", "event_timestamp")
            .withColumn("processing_timestamp", F.current_timestamp())
            .withColumn(
                "traffic_data_mode",
                F.lit("simulated_historical_replay"),
            )
            .withColumn("stream_batch_id", F.lit(batch_id))
            .select(*OUTPUT_COLUMNS)
        )

        # A deterministic per-batch directory makes a retried foreachBatch
        # write idempotent while the streaming checkpoint tracks source progress.
        batch_output_path = output_path / f"batch_id={batch_id:020d}"
        predictions.write.mode("overwrite").json(str(batch_output_path))
        LOGGER.info(
            "Micro-batch %d: wrote %d prediction row(s) to %s.",
            batch_id,
            valid_count,
            batch_output_path,
        )
    except Exception:
        LOGGER.exception("Micro-batch %d failed; stopping the stream.", batch_id)
        raise
    finally:
        parsed.unpersist()


def start_traffic_stream(
    spark: SparkSession,
    settings: StreamingConfig,
    timestamp_format: str,
    regression_model: PipelineModel,
    thresholds: CongestionThresholds,
) -> StreamingQuery:
    """Start the checkpointed JSON file stream and return its active query."""
    input_path = Path(settings.input_path).expanduser().resolve()
    output_path = Path(settings.output_path).expanduser().resolve()
    checkpoint_path = Path(settings.checkpoint_path).expanduser().resolve()
    history_path = Path(settings.history_path).expanduser().resolve()
    if not history_path.exists():
        raise FileNotFoundError(f"Cleaned traffic history not found: {history_path}")
    if not input_path.is_dir():
        raise FileNotFoundError(
            f"Streaming input directory not found: {input_path}. "
            "Start the traffic simulator first or create the directory."
        )
    if (
        output_path.exists()
        and any(output_path.iterdir())
        and not checkpoint_path.exists()
    ):
        raise FileExistsError(
            f"Prediction output is not empty but no checkpoint exists at "
            f"{checkpoint_path}. Choose fresh output and checkpoint paths, or "
            "resume with the matching checkpoint."
        )
    paths = [input_path, output_path, checkpoint_path, history_path]
    for index, first in enumerate(paths):
        for second in paths[index + 1 :]:
            if first == second or first in second.parents or second in first.parents:
                raise ValueError(
                    f"Streaming input, output, and checkpoint paths must not "
                    f"overlap: {first} and {second}"
                )

    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_df = spark.read.parquet(str(history_path))
    missing_history_columns = sorted(
        {"date_time", "traffic_volume"} - set(history_df.columns)
    )
    if missing_history_columns:
        raise ValueError(
            "Cleaned historical data is missing columns required for regression "
            f"lags: {missing_history_columns}"
        )
    history_df = (
        history_df.withColumn("date_time", F.col("date_time").cast("timestamp"))
        .cache()
    )
    history_count = history_df.count()
    if history_count == 0:
        history_df.unpersist()
        raise ValueError(f"Cleaned traffic history is empty: {history_path}")
    LOGGER.info(
        "Loaded %d historical rows for past-only regression lag features.",
        history_count,
    )

    stream_df = (
        spark.readStream.schema(STREAM_SCHEMA)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .option("maxFilesPerTrigger", str(settings.max_files_per_trigger))
        .json(str(input_path))
    )

    query = (
        stream_df.writeStream.foreachBatch(
            lambda batch_df, batch_id: _score_micro_batch(
                batch_df=batch_df,
                batch_id=batch_id,
                history_df=history_df,
                regression_model=regression_model,
                thresholds=thresholds,
                timestamp_format=timestamp_format,
                output_path=output_path,
            )
        )
        .option("checkpointLocation", str(checkpoint_path))
        .trigger(processingTime=settings.trigger_interval)
        .start()
    )
    return query
