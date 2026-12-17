"""Replay cleaned historical observations as newline-delimited JSON files."""

import argparse
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from pyspark.sql import functions as F

from config.settings import (
    DEFAULT_CONFIG_PATH,
    SparkConfig,
    load_config,
    resolve_dataset_path,
)
from data.load_data import TRAFFIC_SCHEMA
from utils.logger import configure_logging
from utils.spark_session import create_spark_session


LOGGER = logging.getLogger(__name__)
SOURCE_COLUMNS = tuple(field.name for field in TRAFFIC_SCHEMA.fields)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay cleaned historical traffic as simulated JSON file arrivals; "
            "this is not a live traffic feed."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration (default: config/config.yaml).",
    )
    parser.add_argument(
        "--source",
        help="Optional cleaned Parquet path; overrides the configured source.",
    )
    parser.add_argument(
        "--output",
        help="Optional streaming input directory; overrides the configured path.",
    )
    parser.add_argument(
        "--start",
        help=(
            "First local hour to replay, as 'YYYY-MM-DD HH:MM:SS'; overrides the "
            "configured start of the test period."
        ),
    )
    parser.add_argument(
        "--interval-seconds",
        type=float,
        help="Delay between emitted files; use 0 for a fast test.",
    )
    parser.add_argument(
        "--records-per-file",
        type=int,
        help="Number of observations in each atomically published JSON file.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        help="Optional finite limit useful for a short test replay.",
    )
    return parser.parse_args()


def _json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_batch(records: list[dict[str, Any]], output_dir: Path, batch_id: int) -> Path:
    final_path = output_dir / f"batch_{batch_id:06d}.json"
    temporary_path = output_dir / f".batch_{batch_id:06d}.json.tmp"
    try:
        with temporary_path.open("x", encoding="utf-8") as file:
            for record in records:
                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                        default=_json_value,
                    )
                )
                file.write("\n")
        if final_path.exists():
            raise FileExistsError(f"Refusing to overwrite simulator file: {final_path}")
        temporary_path.replace(final_path)
    except Exception:
        LOGGER.exception("Could not publish simulated input file %s.", final_path)
        raise
    return final_path


def _simulate(
    source_path: Path,
    output_dir: Path,
    records_per_file: int,
    interval_seconds: float,
    max_records: int | None,
    spark_config: SparkConfig,
    start: str,
) -> int:
    if records_per_file < 1:
        raise ValueError("--records-per-file must be a positive integer.")
    if not math.isfinite(interval_seconds) or interval_seconds < 0:
        raise ValueError("--interval-seconds must be finite and non-negative.")
    if max_records is not None and max_records < 1:
        raise ValueError("--max-records must be a positive integer.")
    datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    if not source_path.exists():
        raise FileNotFoundError(f"Cleaned Parquet source not found: {source_path}")
    if (
        source_path == output_dir
        or source_path in output_dir.parents
        or output_dir in source_path.parents
    ):
        raise ValueError(
            "Simulator output and cleaned Parquet source paths must not overlap."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.glob("*.json")) or any(output_dir.glob(".*.json.tmp")):
        raise FileExistsError(
            f"Streaming input already contains JSON or partial files: {output_dir}. "
            "Use a fresh input directory to avoid replaying stale data."
        )

    spark = create_spark_session(spark_config)
    dataframe = None
    total_written = 0
    batch_id = 0
    pending: list[dict[str, Any]] = []
    try:
        dataframe = spark.read.parquet(str(source_path))
        missing_columns = sorted(set(SOURCE_COLUMNS) - set(dataframe.columns))
        if missing_columns:
            raise ValueError(
                f"Cleaned Parquet source is missing UCI columns: {missing_columns}"
            )
        selected = dataframe.filter(
            F.col("date_time") >= F.to_timestamp(F.lit(start))
        ).select(
            *[
                (
                    F.date_format("date_time", "yyyy-MM-dd HH:mm:ss").alias(
                        "date_time"
                    )
                    if column == "date_time"
                    else F.col(column)
                )
                for column in SOURCE_COLUMNS
            ]
        ).orderBy("date_time")
        LOGGER.info(
            "Replaying observations since %s from %s as SIMULATED data into %s.",
            start,
            source_path,
            output_dir,
        )

        try:
            for row in selected.toLocalIterator():
                if (
                    max_records is not None
                    and total_written + len(pending) >= max_records
                ):
                    break
                record = {
                    column: _json_value(row[column])
                    for column in SOURCE_COLUMNS
                }
                pending.append(record)
                if len(pending) >= records_per_file:
                    batch_id += 1
                    file_path = _write_batch(pending, output_dir, batch_id)
                    total_written += len(pending)
                    pending = []
                    LOGGER.info(
                        "Published %d simulated observations (%s).",
                        total_written,
                        file_path.name,
                    )
                    if interval_seconds:
                        time.sleep(interval_seconds)
            if pending:
                batch_id += 1
                file_path = _write_batch(pending, output_dir, batch_id)
                total_written += len(pending)
                LOGGER.info(
                    "Published final file %s; %d simulated observations total.",
                    file_path.name,
                    total_written,
                )
        except KeyboardInterrupt:
            LOGGER.info("Simulator interrupted; publishing any completed records.")
            if pending:
                batch_id += 1
                _write_batch(pending, output_dir, batch_id)
                total_written += len(pending)
    finally:
        if dataframe is not None:
            dataframe.unpersist()
        spark.stop()

    LOGGER.info(
        "Historical replay finished: %d observations written. "
        "These records are simulated, not live traffic.",
        total_written,
    )
    return total_written


def main() -> None:
    configure_logging()
    args = parse_args()
    try:
        config = load_config(args.config)
        _simulate(
            source_path=resolve_dataset_path(
                args.source or config.streaming.simulation_source_path
            ),
            output_dir=resolve_dataset_path(
                args.output or config.streaming.input_path
            ),
            records_per_file=(
                args.records_per_file
                if args.records_per_file is not None
                else config.streaming.records_per_file
            ),
            interval_seconds=(
                args.interval_seconds
                if args.interval_seconds is not None
                else config.streaming.interval_seconds
            ),
            max_records=args.max_records,
            spark_config=config.spark,
            start=args.start or config.streaming.simulation_start,
        )
    except Exception:
        LOGGER.exception("Historical traffic simulation failed.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
